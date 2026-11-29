"""Earnings announcement dates and EPS surprises (Yahoo Finance).

Post-earnings-announcement drift (Ball & Brown 1968; Bernard & Thomas 1989)
is one of the most persistent documented anomalies: prices keep drifting in
the direction of the earnings surprise for weeks.
"""
from __future__ import annotations

import pandas as pd

from ..config import Settings

EARNINGS_COLUMNS = ["eps_estimate", "eps_actual", "surprise_pct"]


def normalize_earnings(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=EARNINGS_COLUMNS)
    df = df.copy()
    rename = {}
    for c in df.columns:
        lc = str(c).lower()
        if "estimate" in lc:
            rename[c] = "eps_estimate"
        elif "reported" in lc or "actual" in lc:
            rename[c] = "eps_actual"
        elif "surprise" in lc:
            rename[c] = "surprise_pct"
    df = df.rename(columns=rename)
    for c in EARNINGS_COLUMNS:
        if c not in df.columns:
            df[c] = float("nan")
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is None:
        idx = idx.tz_localize("America/New_York")
    df.index = idx.tz_convert("America/New_York")
    df.index.name = "announced"
    out = df[EARNINGS_COLUMNS].apply(pd.to_numeric, errors="coerce")
    missing = out["surprise_pct"].isna() & out["eps_estimate"].notna() & out["eps_actual"].notna()
    est = out["eps_estimate"].abs().where(out["eps_estimate"].abs() > 1e-9)
    out.loc[missing, "surprise_pct"] = ((out["eps_actual"] - out["eps_estimate"]) / est * 100)[missing]
    return out.sort_index()


def get_earnings(symbol: str, settings: Settings, limit: int = 60) -> pd.DataFrame:
    if settings.data_source == "synthetic":
        return normalize_earnings(pd.DataFrame())
    try:
        import yfinance as yf
        raw = yf.Ticker(symbol).get_earnings_dates(limit=limit)
        return normalize_earnings(raw)
    except Exception:
        return normalize_earnings(pd.DataFrame())
