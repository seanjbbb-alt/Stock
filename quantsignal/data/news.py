"""Company news from Alpaca (historical, Benzinga feed), Yahoo Finance
(recent headlines via yfinance) and Yahoo's public RSS feed.

Historical news matters: a sentiment feature can only be *trained* (and
therefore trusted) if we have its history. With Alpaca keys the app pulls
years of headlines and learns how much they matter. Without them, recent
headlines are applied as a small, explicit overlay plus a risk veto.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

import pandas as pd
import requests

from ..config import Settings

ALPACA_NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
YAHOO_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"
USER_AGENT = "Mozilla/5.0 (compatible; QuantSignal/1.0)"


@dataclass
class NewsItem:
    published: pd.Timestamp  # tz-aware UTC
    headline: str
    summary: str = ""
    source: str = ""
    url: str = ""
    symbols: tuple[str, ...] = field(default_factory=tuple)
    score: float | None = None  # filled by the sentiment scorer
    tags: tuple[str, ...] = field(default_factory=tuple)
    relevance: float = 1.0  # how much the story is about the requested symbol (0..1)

    @property
    def text(self) -> str:
        return f"{self.headline}. {self.summary}".strip()


def _utc(ts) -> pd.Timestamp | None:
    try:
        t = pd.Timestamp(ts)
    except (ValueError, TypeError):
        return None
    if pd.isna(t):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def relevance_for(symbol: str, tickers, ordered: bool) -> float:
    """Weight of a story for ``symbol``. Yahoo lists tagged tickers by
    relevance (the subject first); Alpaca's list is unordered, so a story
    tagged with many tickers is treated as a round-up."""
    tickers = [t.upper() for t in tickers or [] if t]
    if not tickers:
        return 1.0
    sym = symbol.upper()
    if sym not in tickers:
        return 0.5
    if ordered:
        return 1.0 / (1 + tickers.index(sym))
    return 1.0 if len(tickers) <= 2 else min(1.0, 2.0 / len(tickers))


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


# ----------------------------------------------------------------- providers
def fetch_alpaca_news(symbol: str, settings: Settings, start: str | None = None,
                      end: str | None = None, max_items: int = 20000,
                      session: requests.Session | None = None) -> list[NewsItem]:
    if not settings.has_alpaca_keys:
        return []
    sess = session or requests.Session()
    headers = {"APCA-API-KEY-ID": settings.alpaca_key_id,
               "APCA-API-SECRET-KEY": settings.alpaca_secret_key}
    params = {"symbols": symbol.upper(), "limit": 50, "sort": "desc",
              "include_content": "false"}
    if start:
        params["start"] = pd.Timestamp(start).strftime("%Y-%m-%dT00:00:00Z")
    if end:
        params["end"] = pd.Timestamp(end).strftime("%Y-%m-%dT23:59:59Z")
    items: list[NewsItem] = []
    while len(items) < max_items:
        resp = sess.get(ALPACA_NEWS_URL, headers=headers, params=params, timeout=30)
        if resp.status_code != 200:
            break
        payload = resp.json()
        for n in payload.get("news") or []:
            ts = _utc(n.get("created_at") or n.get("updated_at"))
            if ts is None or not n.get("headline"):
                continue
            items.append(NewsItem(published=ts, headline=n["headline"].strip(),
                                  summary=_strip_html(n.get("summary", "")),
                                  source=n.get("source", "") or n.get("author", ""),
                                  url=n.get("url", ""), symbols=tuple(n.get("symbols") or ()),
                                  relevance=relevance_for(symbol, n.get("symbols"), ordered=False)))
        token = payload.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    return items


def parse_yfinance_news(raw: list[dict], symbol: str) -> list[NewsItem]:
    """Handle both the legacy and the 2024+ yfinance news payload formats."""
    out: list[NewsItem] = []
    for entry in raw or []:
        content = entry.get("content") if isinstance(entry.get("content"), dict) else None
        if content:  # new format
            title = content.get("title")
            ts = _utc(content.get("pubDate") or content.get("displayTime"))
            provider = (content.get("provider") or {}).get("displayName", "")
            url = ((content.get("canonicalUrl") or {}).get("url")
                   or (content.get("clickThroughUrl") or {}).get("url") or "")
            summary = content.get("summary") or content.get("description") or ""
            tickers = [t.get("symbol") for t in ((content.get("finance") or {}).get("stockTickers") or [])
                       if isinstance(t, dict) and t.get("symbol")]
        else:  # legacy format
            title = entry.get("title")
            published = entry.get("providerPublishTime")
            ts = _utc(pd.to_datetime(published, unit="s")) if published else None
            provider, url, summary = entry.get("publisher", ""), entry.get("link", ""), ""
            tickers = list(entry.get("relatedTickers") or [])
        if title and ts is not None:
            out.append(NewsItem(published=ts, headline=title.strip(),
                                summary=_strip_html(summary), source=provider, url=url,
                                symbols=tuple(tickers) or (symbol.upper(),),
                                relevance=relevance_for(symbol, tickers, ordered=True)))
    return out


def fetch_yahoo_news(symbol: str) -> list[NewsItem]:
    try:
        import yfinance as yf
        return parse_yfinance_news(yf.Ticker(symbol).news or [], symbol)
    except Exception:
        return []


def parse_rss(xml_text: str, symbol: str) -> list[NewsItem]:
    out: list[NewsItem] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        pub = item.findtext("pubDate")
        try:
            ts = _utc(parsedate_to_datetime(pub)) if pub else None
        except (TypeError, ValueError):
            ts = None
        if title and ts is not None:
            out.append(NewsItem(published=ts, headline=title,
                                summary=_strip_html(item.findtext("description") or ""),
                                source=(item.findtext("source") or "Yahoo RSS").strip(),
                                url=(item.findtext("link") or "").strip(),
                                symbols=(symbol.upper(),)))
    return out


def fetch_yahoo_rss(symbol: str, session: requests.Session | None = None) -> list[NewsItem]:
    sess = session or requests.Session()
    try:
        resp = sess.get(YAHOO_RSS_URL, params={"s": symbol, "region": "US", "lang": "en-US"},
                        headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code != 200:
            return []
        return parse_rss(resp.text, symbol)
    except requests.RequestException:
        return []


# ------------------------------------------------------------- orchestration
def dedupe(items: list[NewsItem]) -> list[NewsItem]:
    seen: set[str] = set()
    out: list[NewsItem] = []
    for it in sorted(items, key=lambda n: n.published, reverse=True):
        key = re.sub(r"[^a-z0-9]", "", it.headline.lower())[:90]
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _item_to_dict(it: NewsItem) -> dict:
    return {"published": it.published.isoformat(), "headline": it.headline, "summary": it.summary,
            "source": it.source, "url": it.url, "symbols": list(it.symbols), "relevance": it.relevance}


def cached_alpaca_history(symbol: str, settings: Settings, start: str) -> list[NewsItem]:
    """Full Alpaca news history with an incremental on-disk cache, so only
    headlines newer than the last run are downloaded."""
    path = settings.ensure_cache_dir() / "news" / f"{symbol.upper()}.json"
    cached: list[NewsItem] = []
    if path.is_file():
        try:
            cached = [NewsItem(published=pd.Timestamp(d["published"]), headline=d["headline"],
                               summary=d.get("summary", ""), source=d.get("source", ""),
                               url=d.get("url", ""), symbols=tuple(d.get("symbols", ())),
                               relevance=float(d.get("relevance", 1.0)))
                      for d in json.loads(path.read_text())]
        except (ValueError, KeyError):
            cached = []
    fetch_from = start
    if cached:
        newest = max(it.published for it in cached)
        fetch_from = (newest - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    fresh = fetch_alpaca_news(symbol, settings, start=fetch_from)
    items = dedupe(cached + fresh)
    if fresh or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([_item_to_dict(it) for it in items]))
    cutoff = pd.Timestamp(start, tz="UTC")
    return [it for it in items if it.published >= cutoff]


def latest_news(symbol: str, settings: Settings, since: pd.Timestamp) -> list[NewsItem]:
    """Headlines published at or after ``since`` (for the intraday monitor)."""
    if settings.data_source == "synthetic":
        return []
    items: list[NewsItem] = []
    if settings.has_alpaca_keys:
        items += fetch_alpaca_news(symbol, settings, start=since.strftime("%Y-%m-%d"), max_items=100)
    if not items:
        items += fetch_yahoo_news(symbol) + fetch_yahoo_rss(symbol)
    return [it for it in dedupe(items) if it.published >= since]


def get_news(symbol: str, settings: Settings, historical: bool = False,
             start: str | None = None) -> list[NewsItem]:
    """Recent news by default; full history (Alpaca only) when ``historical``."""
    if settings.data_source == "synthetic":
        return []
    items: list[NewsItem] = []
    if settings.has_alpaca_keys:
        if historical:
            items += cached_alpaca_history(symbol, settings, start or settings.start)
        else:
            recent_start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            items += fetch_alpaca_news(symbol, settings, start=recent_start, max_items=200)
    if not historical or not items:
        items += fetch_yahoo_news(symbol)
        items += fetch_yahoo_rss(symbol)
    return dedupe(items)
