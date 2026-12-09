import copy
import html
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import urlparse

import requests
from langchain_core.tools import tool

from src import config
from src.schemas import NewsLookupInput

logger = logging.getLogger(__name__)
_cache: tuple[float, dict] | None = None
_cache_lock = threading.RLock()


class NewsDataError(ValueError):
    """A news feed is unsafe or unavailable."""


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        elif tag in {"p", "br", "div", "li"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1
        elif tag in {"p", "div", "li"}:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _plain_text(value):
    parser = _TextExtractor()
    parser.feed(value or "")
    return " ".join("".join(parser.parts).split())


def _untrusted(value):
    return f"<untrusted_context>{html.escape(value)}</untrusted_context>"


def _allowed_url(url):
    try:
        parsed = urlparse(url)
        return (
            parsed.scheme == "https"
            and parsed.hostname in config.NEWS_WHITELIST_HOSTS
            and parsed.username is None and parsed.password is None
            and parsed.port in (None, 443)
        )
    except ValueError:
        return False


def _fetch_feed(source, url):
    if config.NEWS_WHITELIST_FEEDS.get(source) != url or not _allowed_url(url):
        raise NewsDataError("News feed URL is not whitelisted.")
    try:
        response = requests.get(
            url, timeout=config.NEWS_REQUEST_TIMEOUT_SECONDS,
            headers={"User-Agent": "Mozilla/5.0"}, allow_redirects=False,
        )
        if 300 <= response.status_code < 400:
            raise NewsDataError("News feed redirects are not permitted.")
        response.raise_for_status()
        data = response.content
        if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
            raise NewsDataError("News feed contains a prohibited XML declaration.")
        root = ET.fromstring(data)
    except (requests.RequestException, ET.ParseError) as error:
        raise NewsDataError("News feed unavailable or invalid.") from error

    items = []
    for item in root.findall(".//item"):
        title = _plain_text(item.findtext("title"))
        summary = _plain_text(item.findtext("description"))
        link = (item.findtext("link") or "").strip()
        published = (item.findtext("pubDate") or "").strip()
        if not title or not published or not _allowed_url(link):
            continue
        try:
            stamp = parsedate_to_datetime(published)
            if stamp.tzinfo is None:
                continue
            published = stamp.astimezone(timezone.utc).isoformat()
        except (TypeError, ValueError, OverflowError):
            continue
        items.append({
            "title": _untrusted(title),
            "summary": _untrusted(summary[:300]),
            "source": source, "url": link, "published_at": published,
        })
    return items


def _matches(item, topic):
    if not topic:
        return True
    terms = [
        term for term in re.findall(r"[a-z0-9]+", topic.casefold())
        if len(term) > 2 and term not in {"news", "market", "markets", "india", "indian", "latest", "today", "the"}
    ]
    if not terms:
        return True
    text = html.unescape(item["title"] + " " + item["summary"]).casefold()
    return any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms)


def get_news_overview(topic_or_ticker=None):
    """Return recent whitelisted feed items with a shared TTL cache."""
    global _cache
    with _cache_lock:
        now = time.monotonic()
        if (
            _cache is not None and _cache[1]["status"] == "ok"
            and now - _cache[0] < config.NEWS_CACHE_TTL_SECONDS
        ):
            result = {**copy.deepcopy(_cache[1]), "cache": "fresh"}
        elif _cache is not None and now < _cache[1].get("_retry_after", 0):
            if _cache[1]["status"] == "unavailable":
                return {"status": "unavailable", "items": []}
            result = {**copy.deepcopy(_cache[1]), "cache": "stale"}
            result.pop("_retry_after", None)
        else:
            items = []
            with ThreadPoolExecutor(max_workers=max(1, len(config.NEWS_WHITELIST_FEEDS))) as executor:
                futures = [
                    (source, executor.submit(_fetch_feed, source, url))
                    for source, url in config.NEWS_WHITELIST_FEEDS.items()
                ]
                for source, future in futures:
                    try:
                        items.extend(future.result())
                    except NewsDataError as error:
                        logger.warning("News feed unavailable (%s): %s", source, error)
            if items:
                items.sort(key=lambda item: item["published_at"], reverse=True)
                result = {
                    "status": "ok", "items": items,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                _cache = (time.monotonic(), copy.deepcopy(result))
                result["cache"] = "live"
            elif _cache is not None and _cache[1]["status"] == "ok":
                _cache[1]["_retry_after"] = time.monotonic() + config.NEWS_REQUEST_TIMEOUT_SECONDS
                result = {**copy.deepcopy(_cache[1]), "cache": "stale"}
                result.pop("_retry_after")
            else:
                _cache = (time.monotonic(), {
                    "status": "unavailable", "items": [],
                    "_retry_after": time.monotonic() + config.NEWS_REQUEST_TIMEOUT_SECONDS,
                })
                return {"status": "unavailable", "items": []}
    result["items"] = [
        item for item in result["items"] if _matches(item, topic_or_ticker)
    ][:config.NEWS_MAX_ITEMS]
    return result


@tool(args_schema=NewsLookupInput)
def fetch_market_news(topic_or_ticker: str | None = None) -> dict:
    """Fetch recent financial headlines from whitelisted sources."""
    return get_news_overview(topic_or_ticker)
