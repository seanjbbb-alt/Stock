"""Daily OHLCV loading from Yahoo Finance, Alpaca, CSV files, or a synthetic
generator (offline demo / tests). All sources are normalised to the same
frame: DatetimeIndex (naive, exchange-local dates) and columns
open, high, low, close, volume — split/dividend adjusted where available.
"""
from __future__ import annotations

import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..config import Settings

OHLCV = ["open", "high", "low", "close", "volume"]
ALPACA_DATA_URL = "https://data.alpaca.markets"


class DataError(RuntimeError):
    pass


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce any provider's frame to the canonical OHLCV layout."""
    if df is None or len(df) == 0:
        raise DataError("empty price frame")
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance.download returns (Price, Ticker) columns.
        for level in range(df.columns.nlevels):
            names = [str(v).lower() for v in df.columns.get_level_values(level)]
            if "close" in names:
                df.columns = names
                break
    else:
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    if "close" not in df.columns and "adj_close" in df.columns:
        df["close"] = df["adj_close"]
    missing = [c for c in OHLCV if c not in df.columns]
    if missing:
        raise DataError(f"price frame missing columns: {missing}")
    out = df[OHLCV].apply(pd.to_numeric, errors="coerce").astype(float)
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    out.index = pd.DatetimeIndex(idx).normalize()
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    for col in ("open", "high", "low"):
        out[col] = out[col].fillna(out["close"])
    out["high"] = out[["high", "open", "close"]].max(axis=1)
    out["low"] = out[["low", "open", "close"]].min(axis=1)
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0)
    if out.empty:
        raise DataError("no valid rows after cleaning")
    return out


# ----------------------------------------------------------------- providers
def fetch_yahoo(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise DataError("yfinance is not installed (pip install yfinance)") from exc
    try:
        hist = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=True, actions=False)
    except Exception as exc:  # network / parsing errors from yfinance
        raise DataError(f"Yahoo download failed for {symbol}: {exc}") from exc
    if hist is None or hist.empty:
        raise DataError(f"Yahoo returned no data for {symbol}")
    return normalize_ohlcv(hist)


def fetch_alpaca_bars(symbol: str, start: str, end: str | None, settings: Settings,
                      session: requests.Session | None = None) -> pd.DataFrame:
    if not settings.has_alpaca_keys:
        raise DataError("Alpaca keys not configured")
    sess = session or requests.Session()
    headers = {"APCA-API-KEY-ID": settings.alpaca_key_id,
               "APCA-API-SECRET-KEY": settings.alpaca_secret_key}
    params = {"timeframe": "1Day", "start": pd.Timestamp(start).strftime("%Y-%m-%d"),
              "adjustment": "all", "limit": 10000, "feed": settings.alpaca_data_feed}
    if end:
        params["end"] = pd.Timestamp(end).strftime("%Y-%m-%d")
    rows: list[dict] = []
    url = f"{ALPACA_DATA_URL}/v2/stocks/{symbol}/bars"
    for _ in range(100):  # pagination guard
        resp = sess.get(url, headers=headers, params=params, timeout=30)
        if resp.status_code != 200:
            raise DataError(f"Alpaca bars {symbol}: HTTP {resp.status_code} {resp.text[:200]}")
        payload = resp.json()
        rows.extend(payload.get("bars") or [])
        token = payload.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    if not rows:
        raise DataError(f"Alpaca returned no bars for {symbol}")
    df = pd.DataFrame(rows).rename(columns={"t": "date", "o": "open", "h": "high",
                                            "l": "low", "c": "close", "v": "volume"})
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return normalize_ohlcv(df.set_index("date"))


def fetch_csv(symbol: str, csv_dir: Path) -> pd.DataFrame:
    path = Path(csv_dir) / f"{symbol.upper()}.csv"
    if not path.is_file():
        raise DataError(f"no CSV at {path}")
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if str(c).lower() in {"date", "datetime", "timestamp"}),
                    df.columns[0])
    df[date_col] = pd.to_datetime(df[date_col])
    return normalize_ohlcv(df.set_index(date_col))


def synthetic_ohlcv(symbol: str, n: int = 2600, end: str | None = None,
                    seed: int | None = None, signal_strength: float = 0.15) -> pd.DataFrame:
    """Regime-switching price path with a weak, *learnable* momentum component.

    Used for the offline demo and for tests. ``signal_strength=0`` produces a
    pure random walk on which no model should find an edge.
    """
    if seed is None:
        seed = zlib.crc32(symbol.upper().encode()) % (2**31)
    rng = np.random.default_rng(seed)
    regime_vol = np.where(rng.random(n) < 0.5, 0.012, 0.022)
    # Persistent regimes: smooth the regime draw.
    regime_vol = pd.Series(regime_vol).rolling(40, min_periods=1).mean().to_numpy()
    drift = np.zeros(n)
    trend = 0.0
    for i in range(n):  # slow AR(1) trend => time-series momentum
        trend = 0.985 * trend + rng.normal(0, 0.00035)
        drift[i] = trend
    eps = rng.standard_t(df=5, size=n) / np.sqrt(5 / 3)  # fat tails, unit variance
    rets = 0.0002 + 6.0 * signal_strength * drift + regime_vol * eps
    close = 50 * np.exp(np.cumsum(rets))
    gap = rng.normal(0, 0.3, n) * regime_vol
    open_ = close / np.exp(rets) * np.exp(gap)
    intraday = np.abs(rng.normal(0, 0.6, n)) * regime_vol
    high = np.maximum(open_, close) * np.exp(intraday)
    low = np.minimum(open_, close) * np.exp(-intraday)
    volume = rng.lognormal(14, 0.4, n) * (1 + 20 * np.abs(rets))
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    idx = pd.bdate_range(end=end_ts, periods=n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": volume}, index=idx)
    df.attrs["synthetic"] = True
    return normalize_ohlcv(df)


# ------------------------------------------------------------- orchestration
def _cache_path(settings: Settings, source: str, symbol: str, start: str) -> Path:
    safe = symbol.upper().replace("/", "_").replace("^", "IDX_")
    return settings.ensure_cache_dir() / "prices" / f"{source}_{safe}_{start}.csv"


def _read_cache(path: Path, max_age_hours: float) -> pd.DataFrame | None:
    if not path.is_file() or (time.time() - path.stat().st_mtime) > max_age_hours * 3600:
        return None
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return normalize_ohlcv(df)
    except Exception:
        return None


def drop_incomplete_bar(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """During the trading day providers return a *partial* bar for today.
    Treating it as a finished day would leak a different distribution into
    the features, so drop it until after the 16:00 New York close."""
    now = now or pd.Timestamp.now(tz="America/New_York")
    if now.tzinfo is None:
        now = now.tz_localize("America/New_York")
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 15):
        return df.iloc[:-1]
    return df


def get_prices(symbol: str, settings: Settings, start: str | None = None,
               end: str | None = None, use_cache: bool = True) -> pd.DataFrame:
    """Load prices for ``symbol`` using ``settings.data_source``.

    ``auto`` tries Yahoo first, then Alpaca (if keys exist), then a CSV file.
    """
    df = _get_prices(symbol, settings, start, end, use_cache)
    return drop_incomplete_bar(df) if end is None else df


def _get_prices(symbol: str, settings: Settings, start: str | None,
                end: str | None, use_cache: bool) -> pd.DataFrame:
    start = start or settings.start
    source = settings.data_source.lower()
    if source == "synthetic":
        return synthetic_ohlcv(symbol, end=end, signal_strength=settings.synthetic_signal)
    order = {"auto": ["yahoo", "alpaca", "csv"], "yahoo": ["yahoo"],
             "alpaca": ["alpaca"], "csv": ["csv"]}.get(source)
    if order is None:
        raise DataError(f"unknown data source '{settings.data_source}'")
    errors: list[str] = []
    for src in order:
        if src == "alpaca" and not settings.has_alpaca_keys:
            continue
        cache = _cache_path(settings, src, symbol, start)
        if use_cache and end is None and src != "csv":
            cached = _read_cache(cache, settings.cache_hours)
            if cached is not None:
                return cached
        try:
            if src == "yahoo":
                df = fetch_yahoo(symbol, start, end)
            elif src == "alpaca":
                df = fetch_alpaca_bars(symbol, start, end, settings)
            else:
                df = fetch_csv(symbol, settings.csv_dir)
        except DataError as exc:
            errors.append(str(exc))
            continue
        if use_cache and end is None and src != "csv":
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache)
        return df
    raise DataError(f"could not load prices for {symbol}: " + " | ".join(errors or ["no source"]))
