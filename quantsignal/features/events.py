"""Earnings-event features (post-earnings-announcement drift)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _effective_positions(announced: pd.DatetimeIndex, index: pd.DatetimeIndex) -> np.ndarray:
    """Session on which an announcement is first tradable. Reports before
    09:30 trade the same day; during/after market hours, the next session."""
    local = announced.tz_convert("America/New_York")
    minutes = local.hour * 60 + local.minute
    next_day = (minutes >= 9 * 60 + 30).astype(int)
    day = local.tz_localize(None).normalize() + pd.to_timedelta(next_day, unit="D")
    pos = index.searchsorted(day, side="left")
    return np.where(pos >= len(index), -1, pos)


def earnings_features(index: pd.DatetimeIndex, earnings: pd.DataFrame | None,
                      memory_days: int = 63) -> pd.DataFrame:
    f = pd.DataFrame(np.nan, index=index, columns=["earn_surprise", "days_since_earn"])
    if earnings is None or earnings.empty:
        return f
    past = earnings.dropna(subset=["eps_actual"])
    if past.empty:
        return f
    pos = _effective_positions(pd.DatetimeIndex(past.index), index)
    surprise = np.full(len(index), np.nan)
    event = np.zeros(len(index), dtype=bool)
    for p, s in zip(pos, past["surprise_pct"].to_numpy()):
        if p >= 0:
            surprise[p] = np.clip(s, -100, 100) if np.isfinite(s) else 0.0
            event[p] = True
    s = pd.Series(surprise, index=index).ffill(limit=memory_days)
    since = np.full(len(index), np.nan)
    last = -1
    for i in range(len(index)):
        if event[i]:
            last = i
        if last >= 0 and i - last <= memory_days:
            since[i] = i - last
    f["earn_surprise"] = s
    f["days_since_earn"] = since
    return f


def days_to_next_earnings(earnings: pd.DataFrame | None, today: pd.Timestamp | None = None) -> float | None:
    """Calendar days until the next scheduled report (for the entry blackout)."""
    if earnings is None or earnings.empty:
        return None
    now = (today or pd.Timestamp.now(tz="America/New_York"))
    if now.tzinfo is None:
        now = now.tz_localize("America/New_York")
    future = [t for t in earnings.index if t >= now]
    if not future:
        return None
    return (min(future) - now).total_seconds() / 86400
