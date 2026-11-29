"""Analyst rating changes and price-target revisions (Yahoo Finance).

- Womack (1996, JF): prices drift in the direction of recommendation
  changes — for weeks after upgrades and for months after downgrades.
- Jegadeesh, Kim, Krische & Lee (2004, JF): *changes* in consensus
  recommendations predict returns better than their levels.
- Brav & Lehavy (2003, JF): price-target revisions carry information beyond
  the rating itself.

Unlike free headline feeds, this history goes back years, so the model can
learn how much these events matter instead of relying on a heuristic.
"""
from __future__ import annotations

import pandas as pd

from ..config import Settings

COLUMNS = ["firm", "to_grade", "from_grade", "action", "pt_action", "pt_current", "pt_prior"]

_ALIASES = {
    "firm": "firm", "tograde": "to_grade", "fromgrade": "from_grade", "action": "action",
    "pricetargetaction": "pt_action", "currentpricetarget": "pt_current",
    "priorpricetarget": "pt_prior",
}


def normalize_analyst_actions(df: pd.DataFrame | None) -> pd.DataFrame:
    """Canonical frame indexed by New York timestamp of the action."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="America/New_York", name="when"))
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        date_col = next((c for c in df.columns if "date" in str(c).lower()), None)
        if date_col is None:
            return normalize_analyst_actions(None)
        df = df.set_index(date_col)
    df.columns = [_ALIASES.get(str(c).replace("_", "").replace(" ", "").lower(), str(c)) for c in df.columns]
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = None
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize("America/New_York") if idx.tz is None else idx.tz_convert("America/New_York")
    out = df[COLUMNS].set_axis(idx).sort_index()
    out.index.name = "when"
    out["action"] = out["action"].astype(str).str.strip().str.lower()
    out["pt_action"] = out["pt_action"].fillna("").astype(str).str.strip().str.lower()
    for c in ("pt_current", "pt_prior"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def get_analyst_actions(symbol: str, settings: Settings) -> pd.DataFrame:
    if settings.data_source == "synthetic":
        return normalize_analyst_actions(None)
    try:
        import yfinance as yf
        return normalize_analyst_actions(yf.Ticker(symbol).upgrades_downgrades)
    except Exception:
        return normalize_analyst_actions(None)
