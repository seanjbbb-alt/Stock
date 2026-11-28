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


def _analyst_sessions(when: pd.DatetimeIndex, index: pd.DatetimeIndex) -> np.ndarray:
    """Session on which an analyst action is first tradable. Date-only
    stamps (midnight) and anything after 09:30 count from the *next*
    session — conservative, since the exact release time is unknown."""
    local = when.tz_convert("America/New_York")
    minutes = local.hour * 60 + local.minute
    pre_open = (minutes > 0) & (minutes < 9 * 60 + 30)
    day = local.tz_localize(None).normalize() + pd.to_timedelta((~pre_open).astype(int), unit="D")
    pos = index.searchsorted(day, side="left")
    return np.where(pos >= len(index), -1, pos)


def analyst_features(index: pd.DatetimeIndex, actions: pd.DataFrame | None,
                     memory: int = 63) -> pd.DataFrame:
    """Rolling net upgrades and price-target revisions (Womack 1996;
    Jegadeesh et al. 2004; Brav & Lehavy 2003). NaN before the first
    recorded action, because coverage is unknown there."""
    cols = ["analyst_net_21", "analyst_net_63", "analyst_pt_net_63", "analyst_days_since", "analyst_last"]
    f = pd.DataFrame(np.nan, index=index, columns=cols)
    if actions is None or actions.empty or len(index) == 0:
        return f
    pos = _analyst_sessions(pd.DatetimeIndex(actions.index), index)
    act = actions["action"].astype(str).str.lower().to_numpy()
    rating = np.where(act == "up", 1.0, np.where(act == "down", -1.0, 0.0))
    pta = actions["pt_action"].fillna("").astype(str).str.lower()
    cur = pd.to_numeric(actions["pt_current"], errors="coerce").to_numpy()
    prior = pd.to_numeric(actions["pt_prior"], errors="coerce").to_numpy()
    pt = np.where(pta.str.startswith("raise").to_numpy(), 1.0,
                  np.where(pta.str.startswith("lower").to_numpy(), -1.0, np.sign(np.nan_to_num(cur - prior))))
    n = len(index)
    net, ptn = np.zeros(n), np.zeros(n)
    keep = pos >= 0
    np.add.at(net, pos[keep], rating[keep])
    np.add.at(ptn, pos[keep], pt[keep])
    first = int(pos[keep].min()) if keep.any() else n
    net_s, pt_s = pd.Series(net, index=index), pd.Series(ptn, index=index)
    f["analyst_net_21"] = net_s.rolling(21, min_periods=1).sum()
    f["analyst_net_63"] = net_s.rolling(63, min_periods=1).sum()
    f["analyst_pt_net_63"] = pt_s.rolling(63, min_periods=1).sum()
    since = np.full(n, np.nan)
    last = np.full(n, np.nan)
    li, ls = -1, 0.0
    for i in range(n):
        if net[i] != 0:
            li, ls = i, float(np.sign(net[i]))
        if li >= 0 and i - li <= memory:
            since[i], last[i] = i - li, ls
        elif i >= first:
            since[i], last[i] = memory, 0.0
    f["analyst_days_since"] = since
    f["analyst_last"] = last
    f.iloc[:first] = np.nan
    return f
