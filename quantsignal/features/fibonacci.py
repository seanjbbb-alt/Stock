"""Fibonacci-sequence features.

Honest note: there is little peer-reviewed evidence that Fibonacci
retracement levels predict returns on their own. They are, however, watched
by many traders, so price behaviour *around* those levels (bounces, breaks)
can carry information. We therefore encode them as features and let the
walk-forward-validated model decide how much weight they deserve.

All swing points are computed causally from a trailing window — no zig-zag
indicator that "repaints" with hindsight.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

RETRACEMENTS = (0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0)
EXTENSIONS = (1.272, 1.618, 2.618)
GOLDEN_RATIO = (1 + 5 ** 0.5) / 2


def fibonacci_sequence(n: int, start: tuple[int, int] = (1, 2)) -> list[int]:
    a, b = start
    out = []
    for _ in range(n):
        out.append(a)
        a, b = b, a + b
    return out


# 5, 8, 13, 21, 34, 55, 89, 144, 233 — used as look-back windows.
FIB_WINDOWS = [x for x in fibonacci_sequence(14) if 5 <= x <= 233]


def rolling_swings(high: pd.Series, low: pd.Series, lookback: int):
    """Trailing swing high/low and how many bars ago each occurred."""
    hv, lv = high.to_numpy(float), low.to_numpy(float)
    n = len(hv)
    sh = np.full(n, np.nan)
    sl = np.full(n, np.nan)
    sh_age = np.full(n, np.nan)
    sl_age = np.full(n, np.nan)
    if n >= lookback:
        wh = sliding_window_view(hv, lookback)
        wl = sliding_window_view(lv, lookback)
        # argmax of reversed window => most recent occurrence of the extreme
        ih = lookback - 1 - np.argmax(wh[:, ::-1], axis=1)
        il = lookback - 1 - np.argmin(wl[:, ::-1], axis=1)
        rows = np.arange(len(wh))
        sh[lookback - 1:] = wh[rows, ih]
        sl[lookback - 1:] = wl[rows, il]
        sh_age[lookback - 1:] = lookback - 1 - ih
        sl_age[lookback - 1:] = lookback - 1 - il
    idx = high.index
    return (pd.Series(sh, idx), pd.Series(sl, idx), pd.Series(sh_age, idx), pd.Series(sl_age, idx))


def retracement_levels(swing_high: float, swing_low: float, uptrend: bool) -> dict[float, float]:
    """Price at each retracement ratio. Up-swing levels are measured down
    from the high; down-swing levels are measured up from the low."""
    rng = swing_high - swing_low
    if uptrend:
        return {r: swing_high - r * rng for r in RETRACEMENTS}
    return {r: swing_low + r * rng for r in RETRACEMENTS}


def extension_levels(swing_high: float, swing_low: float, uptrend: bool) -> dict[float, float]:
    rng = swing_high - swing_low
    if uptrend:
        return {e: swing_low + e * rng for e in EXTENSIONS}
    return {e: swing_high - e * rng for e in EXTENSIONS}


def current_levels(df: pd.DataFrame, lookback: int = 89) -> dict:
    """Latest swing and its levels (used by the dashboard for plotting)."""
    sh, sl, sh_age, sl_age = rolling_swings(df["high"], df["low"], min(lookback, len(df)))
    hi, lo = float(sh.iloc[-1]), float(sl.iloc[-1])
    uptrend = bool(sl_age.iloc[-1] > sh_age.iloc[-1])  # low happened earlier
    return {"swing_high": hi, "swing_low": lo, "uptrend": uptrend,
            "retracements": retracement_levels(hi, lo, uptrend),
            "extensions": extension_levels(hi, lo, uptrend),
            "lookback": lookback}


def fibonacci_features(df: pd.DataFrame, atr: pd.Series, lookback: int = 89) -> pd.DataFrame:
    c, o, l, h = df["close"], df["open"], df["low"], df["high"]
    f = pd.DataFrame(index=df.index)
    sh, sl, sh_age, sl_age = rolling_swings(h, l, lookback)
    rng = (sh - sl).replace(0, np.nan)
    uptrend = (sl_age > sh_age).astype(float).where(sh.notna())

    f["fib_pos"] = (c - sl) / rng  # 0 = at swing low, 1 = at swing high
    f["fib_uptrend"] = uptrend
    retr = np.where(uptrend == 1, (sh - c) / rng, (c - sl) / rng)
    f["fib_retrace"] = pd.Series(retr, index=df.index).where(rng.notna())
    f["fib_swing_age"] = np.minimum(sh_age, sl_age) / lookback

    # Distance (in ATRs) to the nearest retracement level, and which level.
    ratios = np.array(RETRACEMENTS)
    up = (uptrend == 1).to_numpy()
    shv, slv, rngv = sh.to_numpy(), sl.to_numpy(), rng.to_numpy()
    levels = np.where(up[:, None], shv[:, None] - ratios[None, :] * rngv[:, None],
                      slv[:, None] + ratios[None, :] * rngv[:, None])
    cv = c.to_numpy()[:, None]
    dist = np.abs(cv - levels)
    with np.errstate(invalid="ignore"):
        nearest = np.nanargmin(np.where(np.isnan(dist), np.inf, dist), axis=1)
    nearest_dist = dist[np.arange(len(dist)), nearest]
    atr_v = atr.replace(0, np.nan).to_numpy()
    f["fib_near_dist_atr"] = nearest_dist / atr_v
    f["fib_near_ratio"] = np.where(np.isnan(rngv), np.nan, ratios[nearest])
    f["fib_golden_zone"] = ((f["fib_retrace"] >= 0.5) & (f["fib_retrace"] <= 0.65)).astype(float)
    f.loc[f["fib_retrace"].isna(), "fib_golden_zone"] = np.nan

    # Bounce: intraday low tagged a 38.2/50/61.8 level but the close held above it.
    key = np.isin(ratios, (0.382, 0.5, 0.618))
    tol = 0.25 * atr_v[:, None]
    lv, cv1 = l.to_numpy()[:, None], c.to_numpy()[:, None]
    hv = h.to_numpy()[:, None]
    support_hold = ((lv <= levels + tol) & (cv1 > levels))[:, key].any(axis=1)
    resist_reject = ((hv >= levels - tol) & (cv1 < levels))[:, key].any(axis=1)
    bounce = np.where(up, support_hold, -resist_reject.astype(float))
    f["fib_bounce"] = pd.Series(bounce.astype(float), index=df.index).where(rng.notna())
    f["fib_bounce_3d"] = f["fib_bounce"].rolling(3, min_periods=1).sum()

    # Fibonacci EMA ribbon: 8,13,21,34,55,89,144.
    spans = [8, 13, 21, 34, 55, 89, 144]
    emas = pd.concat({s: c.ewm(span=s, adjust=False, min_periods=s).mean() for s in spans}, axis=1)
    bull_pairs = sum((emas[a] > emas[b]).astype(float) for a, b in zip(spans[:-1], spans[1:]))
    f["fib_ribbon_align"] = (bull_pairs / (len(spans) - 1)).where(emas[144].notna())
    f["fib_ribbon_spread"] = emas[8] / emas[144] - 1

    # Momentum consensus across Fibonacci look-backs (5..233 days).
    logc = np.log(c)
    signs = pd.concat({n: np.sign(logc - logc.shift(n)) for n in FIB_WINDOWS}, axis=1)
    f["fib_mom_consensus"] = signs.mean(axis=1).where(signs.notna().all(axis=1))

    # Price relative to the golden-ratio channel around the 89-day mean.
    m89, s89 = c.rolling(89).mean(), c.rolling(89).std()
    f["fib_golden_band"] = (c - m89) / (GOLDEN_RATIO * s89).replace(0, np.nan)
    return f
