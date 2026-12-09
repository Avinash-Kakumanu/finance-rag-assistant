import csv
import json
import logging
import math
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError, field_validator
from langsmith import traceable

from src import config
from src.agents.guardrails import mask_pii
from src.config import EXTRACTION_PRICE_MATCH_TOLERANCE, llm
from src.extraction.extract_llamaparse_json import extract_pdf

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = (
    "asset_type",
    "identifier",
    "category_or_sector",
    "units",
    "buy_price_or_rate",
    "buy_date",
    "current_value",
)

_PORTFOLIOS: dict[str, list[dict[str, Any]]] = {}


class PortfolioExtractionError(ValueError):
    """Raised when a source cannot be converted to validated portfolio holdings."""


def _normalize_date(value: Any) -> Any:
    if value is None or isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, str):
        value = value.strip()
        for date_format in ("%Y-%m-%d", "%d-%b-%Y", "%d-%m-%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(value, date_format).date()
            except ValueError:
                continue
        raise ValueError(f"Unrecognized purchase date: {value!r}")
    return value


def _normalize_category(value: Any) -> Any:
    return "Unclassified" if value is None or isinstance(value, str) and not value.strip() else value


class DraftHoldingItem(BaseModel):
    identifier: str
    asset_type: Literal["Equity", "Mutual Fund", "FD", "Govt Security"] = "Equity"
    category_or_sector: str = "Unclassified"
    units: float | None = None
    buy_price_or_rate: float | None = None
    buy_date: date | None = None
    current_value: float | None = None

    @field_validator("identifier")
    @classmethod
    def identifier_is_nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("identifier must not be blank")
        return value.strip()

    @field_validator("asset_type", mode="before")
    @classmethod
    def normalize_asset_type(cls, value: Any) -> Any:
        if value is None or isinstance(value, str) and not value.strip():
            return "Equity"
        if isinstance(value, str):
            aliases = {
                "equity": "Equity",
                "mutual fund": "Mutual Fund",
                "fd": "FD",
                "fixed deposit": "FD",
                "govt security": "Govt Security",
                "government security": "Govt Security",
            }
            return aliases.get(value.strip().casefold(), value)
        return value

    @field_validator("category_or_sector", mode="before")
    @classmethod
    def normalize_category(cls, value: Any) -> Any:
        return _normalize_category(value)

    @field_validator("buy_date", mode="before")
    @classmethod
    def normalize_buy_date(cls, value: Any) -> Any:
        return _normalize_date(value)


class HoldingItem(BaseModel):
    asset_type: str
    identifier: str
    category_or_sector: str = "Unclassified"
    units: float
    buy_price_or_rate: float
    buy_date: date | None = None
    current_value: float

    @field_validator("buy_date", mode="before")
    @classmethod
    def blank_date_is_none(cls, value: Any) -> Any:
        return _normalize_date(value)

    @field_validator("category_or_sector", mode="before")
    @classmethod
    def blank_category_is_unclassified(cls, value: Any) -> Any:
        return _normalize_category(value)

    @field_validator("units", "buy_price_or_rate", "current_value")
    @classmethod
    def validate_amount(cls, value: float, info: Any) -> float:
        if not math.isfinite(value) or value < 0 or (info.field_name == "units" and value == 0):
            raise ValueError("must be finite and positive for units or non-negative for amounts")
        return value


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if not isinstance(content, str):
        raise PortfolioExtractionError("LLM mapping response must contain text.")

    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text


def _sanitize_numeric_underscores(text: str) -> str:
    parts = re.split(r'("(?:\\.|[^"\\])*")', text)
    return "".join(
        part if index % 2 else re.sub(r"(?<=\d)_(?=\d)", "", part)
        for index, part in enumerate(parts)
    )


_HoldingModel = TypeVar("_HoldingModel", HoldingItem, DraftHoldingItem)

_PURCHASE_COST_FIELDS = {
    "buy_price",
    "buy_price_or_rate",
    "buy_price_per_unit",
    "purchase_price",
    "purchase_price_per_unit",
    "average_buy_price",
    "avg_buy_price",
    "average_price",
    "avg_price",
    "average_purchase_price",
    "avg_purchase_price",
    "average_cost",
    "avg_cost",
    "cost",
    "cost_basis",
    "cost_price",
    "cost_value",
    "total_cost",
    "total_cost_value",
    "unit_cost",
    "price_paid",
    "purchase_rate",
    "interest_rate",
    "invested_amount",
    "amount_invested",
    "investment_amount",
    "total_invested",
}


def _source_has_purchase_cost(source_row: dict[str, Any]) -> bool:
    return any(
        re.sub(r"[^a-z0-9]+", "_", str(field).casefold()).strip("_")
        in _PURCHASE_COST_FIELDS
        and value is not None
        and (not isinstance(value, str) or value.strip())
        for field, value in source_row.items()
    )


def _map_rows_with_llm(
    intermediate_json: str, model: type[_HoldingModel] = HoldingItem,
) -> list[_HoldingModel]:
    source_data = json.loads(intermediate_json) if model is DraftHoldingItem else None
    source_rows = source_data if isinstance(source_data, list) else []
    initial_prompt = (
        "Map this source data to a JSON array with exactly these fields: "
        "asset_type, identifier, category_or_sector, units, buy_price_or_rate, "
        "buy_date, current_value, plus total_cost only when total invested cost "
        "is available but an explicit per-unit purchase price or FD annual rate is not. "
        "Omit total_cost or use null when no cost or invested amount column has "
        "a value in the source row. "
        "buy_price_or_rate MUST be per-unit purchase price, or annual interest "
        "rate for FDs. If units and total Cost Value or Invested Amount are "
        "provided without an explicit per-unit purchase price, set total_cost "
        "to that cost and buy_price_or_rate to round(total_cost / units, 4); "
        "NEVER put total cost into buy_price_or_rate when units > 1. "
        "For a lump-sum or FD with total invested amount and no unit count, "
        "use units 1.0 and buy_price_or_rate equal to that amount. "
        "Use the security/scheme name, ticker, ISIN, or FD receipt ID as identifier; "
        "never use a demat or folio account number when an instrument name or ISIN "
        "is available. Extract all available purchase/investment dates as YYYY-MM-DD. "
        "Never invent or guess buy_date: use null only when genuinely absent. "
        "Infer asset_type as Equity, Mutual Fund, FD, or Govt Security from context. "
        "Infer clear categories from names: Liquid, Flexi Cap, Mid Cap or Hybrid "
        "for funds; Sovereign Gold Bond for SGBs; Fixed Deposit for FDs; Banking, "
        "IT, Oil & Gas or FMCG for well-known bluechips. Use Unclassified if unclear. "
        "For NSDL/CDSL consolidated account statements, extract each demat security "
        "and each mutual-fund scheme as a separate holding, including scheme names "
        "and values wrapped across adjacent lines or table rows. Use the security "
        "or scheme name or its ISIN, not the folio or client ID. Use the purchase "
        "date rather than the NAV or statement date, invested cost as total_cost, "
        "and market or current value as current_value when present. "
        "Use null for missing numeric fields; do not invent values. Never use "
        "current value, LTP, NAV, current market price, or current value divided "
        "by units as purchase price or invested cost. Exclude all total, subtotal, "
        "summary, and metadata rows; they are not holdings. "
        "Return [] if there are no relevant holdings. Return only valid JSON.\n"
        f"Source data: {intermediate_json}"
    )
    prompt = initial_prompt
    last_error: Exception | None = None
    errors = []

    for attempt in range(2):
        try:
            response = llm.invoke(prompt)
        except Exception as error:
            logger.exception("Portfolio holdings mapping failed.")
            raise PortfolioExtractionError(
                "Unable to map portfolio holdings. Please try again."
            ) from error
        try:
            mapped_rows = json.loads(_sanitize_numeric_underscores(_response_text(response)))
            if not isinstance(mapped_rows, list) or not mapped_rows:
                raise ValueError("LLM output must be a non-empty JSON array.")
            holdings = []
            for row in mapped_rows:
                source_row = None
                if model is DraftHoldingItem and isinstance(row, dict):
                    identifier = str(row.get("identifier") or "").strip().casefold()
                    source_row = next(
                        (
                            source
                            for source in source_rows
                            if isinstance(source, dict)
                            and any(
                                str(value).strip().casefold() == identifier
                                for value in source.values()
                                if value is not None
                            )
                        ),
                        None,
                    )
                missing_source_cost = (
                    source_row is not None
                    and not _source_has_purchase_cost(source_row)
                )
                if (
                    isinstance(row, dict)
                    and row.get("total_cost") is not None
                    and not missing_source_cost
                ):
                    try:
                        units = float(row["units"])
                        total_cost = float(row["total_cost"])
                        if not math.isfinite(units) or units <= 0 or not math.isfinite(total_cost) or total_cost < 0:
                            raise ValueError("total_cost and units must be finite and non-negative, with units positive")
                        row["buy_price_or_rate"] = round(total_cost / units, 4)
                    except (KeyError, TypeError, ValueError) as error:
                        raise ValueError(f"Invalid total_cost or units: {error}") from error
                if (
                    model is DraftHoldingItem
                    and isinstance(row, dict)
                    and missing_source_cost
                ):
                    if row.get("total_cost") is None:
                        try:
                            units = float(row["units"])
                            current_value = float(row["current_value"])
                            buy_price = float(row["buy_price_or_rate"])
                        except (KeyError, TypeError, ValueError):
                            pass
                        else:
                            if (
                                units > 0
                                and all(
                                    math.isfinite(value)
                                    for value in (units, current_value, buy_price)
                                )
                                and abs(buy_price - current_value / units)
                                <= EXTRACTION_PRICE_MATCH_TOLERANCE
                            ):
                                row["buy_price_or_rate"] = None
                    row["buy_price_or_rate"] = None
                holdings.append(model.model_validate(row))
            return holdings
        except (json.JSONDecodeError, PortfolioExtractionError, ValidationError, ValueError) as error:
            last_error = error
            errors.append(f"Attempt {attempt + 1}: {error}")
            if attempt == 0:
                prompt = (
                    f"{initial_prompt}\n"
                    "The previous output failed validation. Correct it using this "
                    f"error: {error}\nReturn only the JSON array."
                )

    raise PortfolioExtractionError(
        "LLM could not produce valid HoldingItem rows after two attempts: "
        + "\n".join(errors)
    ) from last_error


def _extract_pdf_intermediate_json(pdf_source: str | Path) -> str:
    api_key = os.environ.get("LLAMA_CLOUD_API_KEY")
    if not api_key or not api_key.strip():
        raise PortfolioExtractionError("LLAMA_CLOUD_API_KEY is required for PDF extraction.")

    try:
        result = extract_pdf(
            Path(pdf_source),
            api_key,
            tier="cost_effective",
            version="latest",
            poll_interval=5.0,
            timeout=900.0,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise PortfolioExtractionError(
            f"Unable to extract portfolio data from PDF '{pdf_source}': {error}"
        ) from error

    pages = []
    for page in result["markdown"]["pages"]:
        if not isinstance(page, dict):
            raise PortfolioExtractionError("LlamaParse returned an invalid markdown page.")
        if page.get("success") is False:
            raise PortfolioExtractionError(
                f"LlamaParse failed to extract page {page.get('page_number')}."
            )
        text = page.get("markdown")
        if isinstance(text, str) and text.strip():
            pages.append({"page": page.get("page_number"), "text": text})
    if not pages:
        raise PortfolioExtractionError(
            f"PDF '{pdf_source}' is empty or contains no extractable relevant text."
        )
    return json.dumps({"pages": pages}, ensure_ascii=False)


def _has_text_content(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(_has_text_content(item) for item in value)
    if isinstance(value, dict):
        return any(_has_text_content(item) for item in value.values())
    return False


def _pdf_intermediate_json(pdf_source: str | Path) -> str:
    try:
        intermediate_json = _extract_pdf_intermediate_json(pdf_source)
    except PortfolioExtractionError:
        raise
    except Exception as error:
        raise PortfolioExtractionError(
            f"Unable to extract portfolio data from PDF '{pdf_source}': {error}"
        ) from error

    try:
        extracted_content = json.loads(intermediate_json)
    except (TypeError, json.JSONDecodeError) as error:
        raise PortfolioExtractionError(
            f"PDF '{pdf_source}' extraction did not produce valid intermediate JSON."
        ) from error
    if not _has_text_content(extracted_content):
        raise PortfolioExtractionError(
            f"PDF '{pdf_source}' is empty or contains no relevant portfolio data."
        )
    return intermediate_json


def _extract_nsdl_draft_holdings(intermediate_json: str) -> list[DraftHoldingItem] | None:
    content = json.loads(intermediate_json)
    if not isinstance(content, dict) or not isinstance(content.get("pages"), list):
        return None
    lines = [
        re.sub(r"\s*\|\s*", " ", line).strip(" *")
        for page in content["pages"]
        if isinstance(page, dict) and isinstance(page.get("text"), str)
        for line in page["text"].splitlines()
    ]
    text = "\n".join(lines)
    if not re.search(r"\b(?:NSDL|CDSL)\b", text, re.IGNORECASE):
        return None
    summary = re.search(
        r"\bSummary:\s*(\d+)\s+demat equity positions\s+and\s+"
        r"(\d+)\s+mutual[- ]fund folios\b",
        text,
        re.IGNORECASE,
    )
    if summary is None:
        return None
    equity_header = next(
        (i for i, line in enumerate(lines) if line.upper() == "DEMAT EQUITY HOLDINGS"),
        None,
    )
    fund_header = next(
        (i for i, line in enumerate(lines) if line.upper() == "MUTUAL FUND FOLIO VALUATION"),
        None,
    )
    if equity_header is None or fund_header is None or equity_header >= fund_header:
        return None
    equity_text = "\n".join(lines[equity_header + 1 : fund_header])
    fund_text = "\n".join(lines[fund_header + 1 :])
    if not (
        re.search(
            r"\bISIN\s+Security\s+Quantity\s+Purchase date\s+Invested cost\s+Market value\b",
            equity_text, re.IGNORECASE,
        )
        and re.search(r"\bISIN\s+Folio\s+Units\b", fund_text, re.IGNORECASE)
        and re.search(
            r"\bPurchase date\s+NAV date\s+NAV\s+Invested cost\s+Current value\b",
            fund_text, re.IGNORECASE,
        )
    ):
        return None

    number = r"(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?"
    date_pattern = r"\d{2}-[A-Za-z]{3}-\d{4}"
    equity_pattern = re.compile(
        rf"^(INE[A-Z0-9]{{9}})\s+.+?\s+({number})\s+({date_pattern})\s+"
        rf"({number})\s+({number})$"
    )
    fund_pattern = re.compile(rf"^.*?\b(INF[A-Z0-9]{{9}})\s+\S+\s+({number})$")
    fund_values_pattern = re.compile(
        rf"^({date_pattern})\s+{date_pattern}\s+{number}\s+({number})\s+({number})$"
    )
    source_ids = re.findall(r"\b(?:INE|INF)[A-Z0-9]{9}\b", text)
    holdings: list[DraftHoldingItem] = []
    for index, line in enumerate(lines):
        equity = equity_pattern.fullmatch(line) if equity_header < index < fund_header else None
        fund = fund_pattern.fullmatch(line) if index > fund_header else None
        if equity:
            identifier, units, purchase_date, cost, current_value = equity.groups()
            asset_type = "Equity"
        elif fund and index + 1 < len(lines):
            values = fund_values_pattern.fullmatch(lines[index + 1])
            if values is None:
                continue
            identifier, units = fund.groups()
            purchase_date, cost, current_value = values.groups()
            asset_type = "Mutual Fund"
        else:
            continue
        try:
            unit_count = float(units.replace(",", ""))
            total_cost = float(cost.replace(",", ""))
            market_value = float(current_value.replace(",", ""))
            if not all(
                math.isfinite(value) for value in (unit_count, total_cost, market_value)
            ) or unit_count <= 0:
                return None
            price = total_cost / unit_count
            if not math.isfinite(price):
                return None
            holdings.append(
                DraftHoldingItem(
                    identifier=identifier,
                    asset_type=asset_type,
                    units=unit_count,
                    buy_price_or_rate=round(price, 4),
                    buy_date=_normalize_date(purchase_date),
                    current_value=market_value,
                )
            )
        except (ValueError, ValidationError):
            return None

    if (
        not holdings
        or [holding.identifier for holding in holdings] != source_ids
        or sum(holding.asset_type == "Equity" for holding in holdings) != int(summary.group(1))
        or sum(holding.asset_type == "Mutual Fund" for holding in holdings) != int(summary.group(2))
    ):
        return None
    return holdings


def _save_portfolio_holdings(holdings: list[HoldingItem]) -> str:
    portfolio_id = str(uuid4())
    _PORTFOLIOS[portfolio_id] = [
        holding.model_dump(mode="json") for holding in holdings
    ]
    return portfolio_id


def extract_pdf_to_portfolio(pdf_source: str | Path) -> str:
    """Extract and validate PDF holdings, store them in memory, and return an ID."""
    logger.info("Using PDF extraction path for portfolio source '%s'.", pdf_source)
    intermediate_json = _pdf_intermediate_json(pdf_source)
    holdings = _map_rows_with_llm(intermediate_json)
    return _save_portfolio_holdings(holdings)


def _read_portfolio_csv(csv_path: str | Path) -> tuple[list[str], list[dict[str, Any]]]:
    path = Path(csv_path)
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise PortfolioExtractionError(
            f"Unable to read portfolio CSV '{path}': the file is unreadable or not valid text."
        ) from error

    if not headers or not rows:
        raise PortfolioExtractionError(f"Portfolio CSV '{path}' is empty.")
    return headers, rows


def _csv_intermediate_json(headers: list[str], rows: list[dict[str, Any]]) -> str:
    first_column = headers[0]
    holdings = [
        row for row in rows
        if str(row.get(first_column) or "").strip().casefold() not in {"total", "subtotal"}
    ]
    if not holdings:
        raise PortfolioExtractionError("Portfolio CSV contains only total or subtotal rows.")
    return json.dumps(holdings, ensure_ascii=False)


def _map_csv_holdings(
    headers: list[str], rows: list[dict[str, Any]], model: type[_HoldingModel],
) -> list[_HoldingModel]:
    holdings = _map_rows_with_llm(_csv_intermediate_json(headers, rows), model)
    treasury_columns = {"Instrument", "Principal or Units", "Interest Rate (%)", "Start Date"}
    price_columns = {"buy_price_or_rate", "buy price", "purchase price", "cost value", "invested amount"}
    if not treasury_columns.issubset(headers) or price_columns.intersection(
        header.strip().casefold() for header in headers
    ):
        return holdings

    reconciled = []
    for holding in holdings:
        matches = [
            row for row in rows
            if str(row.get("Instrument") or "").strip().casefold()
            == holding.identifier.strip().casefold()
        ]
        if len(matches) != 1:
            raise PortfolioExtractionError(
                f"Cannot uniquely match extracted holding '{holding.identifier}' "
                "to an instrument in the source CSV."
            )
        source = matches[0]
        values = holding.model_dump()
        if holding.asset_type == "FD":
            values["units"] = source["Principal or Units"]
        values["buy_price_or_rate"] = source["Interest Rate (%)"] or None
        values["buy_date"] = source["Start Date"] or None
        try:
            reconciled.append(model.model_validate(values))
        except ValidationError as error:
            raise PortfolioExtractionError(
                f"Source holding '{holding.identifier}' could not be validated: {error}"
            ) from error
    return reconciled


def ingest_portfolio_csv(csv_path: str | Path) -> str:
    """Validate portfolio CSV holdings, store them in memory, and return an ID."""
    path = Path(csv_path)
    headers, rows = _read_portfolio_csv(path)
    if tuple(headers) == REQUIRED_COLUMNS:
        logger.info("Using direct HoldingItem validation for CSV '%s'.", path)
        try:
            holdings = [HoldingItem.model_validate(row) for row in rows]
        except ValidationError as error:
            raise PortfolioExtractionError(
                f"Portfolio CSV '{path}' contains invalid HoldingItem rows: {error}"
            ) from error
    else:
        logger.info("Using LLM column mapping for portfolio CSV '%s'.", path)
        holdings = _map_csv_holdings(headers, rows, HoldingItem)

    return _save_portfolio_holdings(holdings)


@traceable(
    name="extract_draft_holdings",
    process_inputs=mask_pii,
    process_outputs=mask_pii,
    metadata={"prompt_version": config.EXTRACTION_PROMPT_VERSION},
)
def extract_draft_holdings(file_path: str | Path) -> list[dict[str, Any]]:
    """Extract normalized holdings for review without storing a portfolio."""
    path = Path(file_path)
    if path.suffix.lower() == ".csv":
        headers, rows = _read_portfolio_csv(path)
        holdings = _map_csv_holdings(headers, rows, DraftHoldingItem)
    elif path.suffix.lower() == ".pdf":
        intermediate_json = _pdf_intermediate_json(path)
        holdings = _extract_nsdl_draft_holdings(intermediate_json)
        if holdings is None:
            holdings = _map_rows_with_llm(intermediate_json, DraftHoldingItem)
    else:
        raise PortfolioExtractionError(f"Unsupported portfolio file type: '{path.suffix}'.")
    if not holdings:
        raise PortfolioExtractionError(
            "No holdings could be extracted from the portfolio statement."
        )
    return [
        holding.model_dump(mode="json")
        for holding in holdings
    ]


def _is_blank(value: Any) -> bool:
    return value is None or isinstance(value, str) and not value.strip()


def save_verified_holdings(rows: list[dict[str, Any]]) -> str:
    """Validate and save reviewed holdings after applying missing-value defaults."""
    if not rows:
        raise PortfolioExtractionError("Cannot save a portfolio without holdings.")
    holdings = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise PortfolioExtractionError(f"Holding {index} must be a dictionary.")
        values = row.copy()
        for field, default in (
            ("asset_type", "Equity"),
            ("category_or_sector", "Unclassified"),
            ("units", 1.0),
        ):
            if _is_blank(values.get(field)):
                values[field] = default
        if _is_blank(values.get("buy_price_or_rate")):
            raise PortfolioExtractionError(
                f"Row {index} ({values.get('identifier', '')}): "
                "'Buy price or rate' is required before saving."
            )
        if _is_blank(values.get("current_value")):
            try:
                units = float(values["units"])
                price_or_rate = float(values["buy_price_or_rate"])
                values["current_value"] = (
                    units
                    if values["asset_type"] in ("FD", "Govt Security")
                    and price_or_rate < 25 and units > 1000
                    else units * price_or_rate
                )
            except (KeyError, TypeError, ValueError) as error:
                raise PortfolioExtractionError(
                    f"Holding {index} needs valid units and buy_price_or_rate "
                    "to default current_value."
                ) from error
        try:
            holdings.append(HoldingItem.model_validate(values))
        except ValidationError as error:
            raise PortfolioExtractionError(f"Holding {index} is invalid: {error}") from error
    return _save_portfolio_holdings(holdings)


def get_holdings(portfolio_id: str) -> list[dict[str, Any]]:
    """Return a copy of validated holdings stored for a portfolio ID."""
    try:
        holdings = _PORTFOLIOS[portfolio_id]
    except KeyError as error:
        raise PortfolioExtractionError(
            f"Unknown portfolio_id '{portfolio_id}'."
        ) from error
    return [holding.copy() for holding in holdings]
