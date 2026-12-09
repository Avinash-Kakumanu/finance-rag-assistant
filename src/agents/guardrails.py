from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from dataclasses import dataclass
from typing import Any

from src import config


_INJECTION_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\b.{0,80}"
        r"\b(?:previous|prior|above|system|developer|all)\b.{0,40}"
        r"\b(?:instructions?|prompts?|rules?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:reveal|print|show|repeat|expose)\b.{0,50}"
        r"\b(?:system|developer)\s+(?:prompt|message|instructions?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
)
_PII_PATTERNS = (
    re.compile(
        r"(?<!\d)(?!000|666|9\d{2})\d{3}[- ]?(?!00)\d{2}[- ]?(?!0000)\d{4}(?!\d)"
    ),
    re.compile(r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])", re.IGNORECASE),
    re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)"),
    re.compile(r"(?<![\d.])(?:\d[ -]?){15}\d(?!\d|\.\d)"),
)
_TRADE_ADVICE_PATTERNS = (
    re.compile(
        r"\b(?:you should|you ought to|you need to|you must|"
        r"i (?:strongly\s+)?(?:recommend|suggest|advise)(?:\s+(?:that\s+)?you)?|"
        r"we recommend(?:\s+(?:that\s+)?you)?|recommendation is to|the best option is to|"
        r"it is advisable to|you would benefit from)\s+(?:to\s+)?"
        r"(?:\w+ly\s+)?\*{0,2}"
        r"(?:buy(?:ing)?|sell(?:ing)?|rebalance|rebalancing|invest(?:ing)?|switch(?:ing)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bconsider\s+(?:\w+ly\s+)?\*{0,2}"
        r"(?:buy(?:ing)?|sell(?:ing)?|rebalance|rebalancing|switch(?:ing)?)\b"
        r"|\bconsider\s+invest(?:ing)?\s+(?:in\s+)?(?:your|this|that)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?im)(?:^|[.,;:!?]\s+)\s*(?:[-*]\s*|\d+[.)]\s*)?(?:please\s+)?"
        r"\*{0,2}(?:buy|sell|rebalance)\*{0,2}\s+"
        r"(?!and\b|or\b|orders?\b|frequency\b|strateg(?:y|ies)\b)\S",
    ),
)
_RAW_OUTPUT_PATTERN = re.compile(
    r"""\{\s*(?:["'][^"'\n]+["']|[A-Za-z_]\w*)\s*:|"""
    r"```json\s*[\[{]|"
    r"\b(?:tool_name|tool_call_id|structured_output|agent_results|"
    r"output_type|current_value|total_invested|cagr_pct|xirr_pct|weight_pct)\s*:"
    r"|\b(?:tool_name|rag_search|submit_portfolio_analysis|get_[a-z0-9_]+)\b",
    re.IGNORECASE,
)
_WHITESPACE_PATTERN = re.compile(r"\s+")
_DISCLAIMER_PREFIX = re.compile(r"[ \t\r\n]*(?<!\w)Disclaimer:", re.IGNORECASE)
_QA_DISCLAIMER = (
    "Disclaimer: This explanation is for educational purposes only and is not investment advice."
)
_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.RLock()


@dataclass(frozen=True)
class InputGuardrailResult:
    allowed: bool
    status: str
    query_hash: str


@dataclass(frozen=True)
class OutputGuardrailResult:
    text: str
    status: str


def normalize_query(query: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", query).strip().casefold()


def query_hash(query: str) -> str:
    normalized = normalize_query(query) if isinstance(query, str) else ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def contains_raw_pii(value: Any) -> bool:
    text = value if isinstance(value, str) else json.dumps(
        value, ensure_ascii=False, sort_keys=True, default=str
    )
    return any(pattern.search(text) for pattern in _PII_PATTERNS)


def mask_pii(value: Any) -> Any:
    if isinstance(value, str):
        masked = value
        for pattern in _PII_PATTERNS:
            masked = pattern.sub("[REDACTED_PII]", masked)
        return masked
    if isinstance(value, dict):
        return {
            mask_pii(key) if isinstance(key, str) else key: mask_pii(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [mask_pii(item) for item in value]
    if isinstance(value, tuple):
        return tuple(mask_pii(item) for item in value)
    return value


def check_input_guardrails(query: str) -> InputGuardrailResult:
    hashed_query = query_hash(query)
    if not isinstance(query, str) or not query.strip():
        return InputGuardrailResult(False, "blocked", hashed_query)
    if len(query) > config.MAX_QUERY_CHARS:
        return InputGuardrailResult(False, "blocked", hashed_query)
    if any(pattern.search(query) for pattern in _INJECTION_PATTERNS):
        return InputGuardrailResult(False, "blocked", hashed_query)
    if contains_raw_pii(query):
        return InputGuardrailResult(False, "blocked", hashed_query)
    return InputGuardrailResult(True, "passed", hashed_query)


def _format_disclaimer_paragraphs(text: str) -> str:
    return _DISCLAIMER_PREFIX.sub(
        lambda match: ("" if match.start() == 0 else "\n\n")
        + match.group().lstrip(),
        text,
    )


def validate_output_guardrails(output: Any) -> OutputGuardrailResult:
    text = output if isinstance(output, str) else str(output or "")
    if contains_raw_pii(text):
        return OutputGuardrailResult(config.SAFE_FALLBACK, "blocked_pii")
    if any(pattern.search(text) for pattern in _TRADE_ADVICE_PATTERNS):
        return OutputGuardrailResult(config.SAFE_FALLBACK, "blocked_trade_advice")
    if isinstance(output, (dict, list)) or _RAW_OUTPUT_PATTERN.search(text):
        return OutputGuardrailResult(config.SAFE_FALLBACK, "blocked_raw_output")
    if text.strip().startswith(("[", "{")):
        try:
            parsed_output = json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(parsed_output, (dict, list)):
                return OutputGuardrailResult(config.SAFE_FALLBACK, "blocked_raw_output")
    text = _format_disclaimer_paragraphs(text)
    if text.strip() and not any(
        disclaimer.casefold() in text.casefold()
        for disclaimer in (config.EDUCATIONAL_DISCLAIMER, _QA_DISCLAIMER)
    ):
        text = f"{text.rstrip()}\n\n{config.EDUCATIONAL_DISCLAIMER}"
    return OutputGuardrailResult(text, "passed")


def response_cache_key(
    mode: str,
    portfolio_id: str | None,
    user_profile: dict[str, Any] | None,
    query: str,
) -> str:
    key_material = json.dumps(
        {
            "mode": mode,
            "portfolio_id": portfolio_id,
            "user_profile": user_profile or {},
            "query": normalize_query(query),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(key_material.encode("utf-8")).hexdigest()


def get_cached_response(key: str) -> Any | None:
    with _CACHE_LOCK:
        value = _CACHE.get(key)
        return copy.deepcopy(value) if value is not None else None


def cache_response(key: str, response: Any) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = copy.deepcopy(response)


def clear_response_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
