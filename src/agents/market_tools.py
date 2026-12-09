import copy
import html
import logging
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from urllib.parse import quote

import requests
from langchain_core.tools import tool

from src import config
from src.schemas import MarketSnapshotInput

logger = logging.getLogger(__name__)
_cache: dict[str, tuple[float, dict]] = {}
_cache_lock = threading.RLock()
_TICKER = re.compile(r"^(?:\^[A-Z0-9]+|[A-Z0-9][A-Z0-9.-]{0,29})$")


class MarketDataError(ValueError):
    """A market data request or response could not be used."""


def _number(value):
    if isinstance(value, dict):
        value = value.get("raw")
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    return value if math.isfinite(value) else None


def _request(url, params, session=None):
    for attempt in range(2):
        try:
            get = session.get if session is not None else requests.get
            response = get(
                url, params=params, timeout=config.MARKET_REQUEST_TIMEOUT_SECONDS,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            if attempt:
                raise MarketDataError("Market provider request failed") from error
    raise MarketDataError("Market provider request failed")


def _yahoo_authenticated_summary(encoded):
    with requests.Session() as session:
        for attempt in range(2):
            try:
                cookie_response = session.get(
                    config.MARKET_YAHOO_COOKIE_URL, timeout=config.MARKET_REQUEST_TIMEOUT_SECONDS,
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                if cookie_response.status_code != 404:
                    cookie_response.raise_for_status()
                crumb_response = session.get(
                    config.MARKET_YAHOO_CRUMB_URL, timeout=config.MARKET_REQUEST_TIMEOUT_SECONDS,
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                crumb_response.raise_for_status()
                crumb = crumb_response.text.strip()
                if not crumb:
                    raise MarketDataError("Market provider returned an empty session token")
                return _request(
                    config.MARKET_YAHOO_SUMMARY_URL.format(ticker=encoded),
                    {"modules": "price,summaryDetail", "crumb": crumb}, session=session,
                )
            except (requests.RequestException, MarketDataError) as error:
                if attempt:
                    raise MarketDataError("Market valuation data unavailable") from error
    raise MarketDataError("Market valuation data unavailable")


def _untrusted(text):
    return f"<untrusted_context>{html.escape(str(text or ''))}</untrusted_context>"


def _yahoo(ticker):
    encoded = quote(ticker, safe="")
    payload = _request(
        config.MARKET_YAHOO_CHART_URL.format(ticker=encoded),
        {"range": "1y", "interval": "1d"},
    )
    try:
        result = payload["chart"]["result"][0]
        meta = result["meta"]
        price = _number(meta.get("regularMarketPrice"))
        if price is None:
            raise MarketDataError("Market provider returned no price")
        previous = _number(meta.get("previousClose"))
        closes = result.get("indicators", {}).get("quote", [{}])[0].get("close", [])
        timestamps = result.get("timestamp", [])
        history = [
            {"date": datetime.fromtimestamp(ts, timezone.utc).date().isoformat(), "value": val}
            for ts, close in zip(timestamps, closes)
            if (val := _number(close)) is not None
        ]
        observed_at = _number(meta.get("regularMarketTime"))
        if observed_at is None:
            raise MarketDataError("Market provider returned no update time")
        observed_date = datetime.fromtimestamp(observed_at, timezone.utc).date().isoformat()
        if previous is None and history:
            previous_history = history[:-1] if history[-1]["date"] == observed_date else history
            previous = previous_history[-1]["value"] if previous_history else None
        snapshot = {
            "ticker": ticker, "name": _untrusted(meta.get("longName") or meta.get("shortName") or ticker),
            "price": price, "currency": str(meta.get("currency") or ""),
            "updated_at": datetime.fromtimestamp(observed_at, timezone.utc).isoformat(),
            "day_change_pct": round((price / previous - 1) * 100, 2) if previous else None,
            "year_change_pct": round((price / history[0]["value"] - 1) * 100, 2)
            if history and history[0]["date"] != observed_date and history[0]["value"] else None,
            "year_high": _number(meta.get("fiftyTwoWeekHigh")),
            "year_low": _number(meta.get("fiftyTwoWeekLow")),
            "market_cap": None, "pe_ratio": None, "history": history,
        }
        for period in ("day", "year"):
            change = snapshot[f"{period}_change_pct"]
            snapshot[f"{period}_change_magnitude_pct"] = abs(change) if change is not None else None
            snapshot[f"{period}_direction"] = (
                "down" if change < 0 else "up" if change > 0 else "unchanged"
            ) if change is not None else None
    except (KeyError, IndexError, TypeError, OverflowError, OSError) as error:
        raise MarketDataError("Invalid market provider response") from error

    try:
        try:
            response = _request(config.MARKET_YAHOO_SUMMARY_URL.format(ticker=encoded), {
                "modules": "price,summaryDetail",
            })
        except MarketDataError:
            response = _yahoo_authenticated_summary(encoded)
        summary = response["quoteSummary"]["result"][0]
        snapshot["market_cap"] = _number(summary.get("price", {}).get("marketCap"))
        pe_ratio = _number(summary.get("summaryDetail", {}).get("trailingPE"))
        snapshot["pe_ratio"] = round(pe_ratio, 2) if pe_ratio is not None else None
    except (MarketDataError, KeyError, IndexError, TypeError):
        logger.info("Optional Yahoo valuation data unavailable for %s", ticker)
    return snapshot


def _alpha_vantage(ticker, api_key):
    data = _request(config.MARKET_ALPHA_VANTAGE_URL, {
        "function": "GLOBAL_QUOTE", "symbol": ticker, "apikey": api_key,
    })
    try:
        quote_data = data["Global Quote"]
        price = float(quote_data["05. price"])
        change = float(quote_data["10. change percent"].rstrip("%"))
        day = quote_data["07. latest trading day"]
        datetime.fromisoformat(day)
        if not math.isfinite(price) or not math.isfinite(change):
            raise ValueError("Non-finite quote")
    except (KeyError, TypeError, ValueError) as error:
        raise MarketDataError("Alpha Vantage returned no usable quote") from error
    return {
        "ticker": ticker, "name": _untrusted(ticker), "price": price,
        "currency": "", "updated_at": f"{day} (trading date; time unavailable)",
        "day_change_pct": change, "year_high": None, "year_low": None,
        "year_change_pct": None,
        "day_change_magnitude_pct": abs(change),
        "day_direction": "down" if change < 0 else "up" if change > 0 else "unchanged",
        "market_cap": None, "pe_ratio": None, "history": [],
    }


def _fetch(ticker):
    now = time.monotonic()
    with _cache_lock:
        entry = _cache.get(ticker)
        if entry and now - entry[0] < config.MARKET_CACHE_TTL_SECONDS:
            logger.info("Market cache hit: %s", ticker)
            return {**copy.deepcopy(entry[1]), "status": "ok", "cache": "fresh"}
        try:
            try:
                snapshot = _yahoo(ticker)
            except MarketDataError:
                key = os.getenv("ALPHAVANTAGE_API_KEY")
                if not key:
                    raise
                snapshot = _alpha_vantage(ticker, key)
            _cache[ticker] = (time.monotonic(), copy.deepcopy(snapshot))
            return {**snapshot, "status": "ok", "cache": "live"}
        except MarketDataError:
            logger.warning("Market provider unavailable for %s", ticker)
            if entry:
                return {**copy.deepcopy(entry[1]), "status": "ok", "cache": "stale"}
            return {"ticker": ticker, "status": "unavailable"}


def fetch_market_overview(tickers=None, include_history=True):
    """Fetch one or two symbols through the shared quote cache."""
    validated = MarketSnapshotInput(
        tickers=list(config.MARKET_DEFAULT_INDICES) if tickers is None else tickers,
        include_history=include_history,
    )
    normalized = [ticker.strip().upper() for ticker in validated.tickers]
    if any(not _TICKER.fullmatch(ticker) for ticker in normalized):
        raise MarketDataError("Use valid ticker symbols, such as TCS.NS or ^NSEI.")
    snapshots = [_fetch(ticker) for ticker in normalized]
    if not include_history:
        for item in snapshots:
            item.pop("history", None)
    return {
        "status": "ok" if any(item["status"] == "ok" for item in snapshots) else "unavailable",
        "history_years": 1,
        "snapshots": snapshots,
    }


@tool(args_schema=MarketSnapshotInput)
def get_market_snapshot(tickers: list[str], include_history: bool = True) -> dict:
    """Fetch current or cached market snapshots for one or two ticker symbols."""
    return fetch_market_overview(tickers, include_history)
