"""Targets. Labels look into the future by design; features never do."""
from __future__ import annotations

import numpy as np
import pandas as pd


def forward_return(close: pd.Series, horizon: int) -> pd.Series:
    return close.shift(-horizon) / close - 1


def fixed_horizon_labels(close: pd.Series, horizon: int, threshold: float = 0.0) -> pd.Series:
    fwd = forward_return(close, horizon)
    y = (fwd > threshold).astype(float)
    return y.where(fwd.notna())


def triple_barrier_labels(df: pd.DataFrame, horizon: int, vol: pd.Series,
                          pt_mult: float = 1.5, sl_mult: float = 1.5) -> pd.Series:
    """López de Prado (2018) triple-barrier method: 1 if the profit-taking
    barrier is touched before the stop-loss barrier within ``horizon`` days;
    0 if the stop is touched first; otherwise the sign of the final return."""
    c, h, l = df["close"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy()
    sig = (vol * np.sqrt(horizon)).to_numpy()
    n = len(c)
    out = np.full(n, np.nan)
    for t in range(n - horizon):
        if not np.isfinite(sig[t]) or sig[t] <= 0:
            continue
        up, dn = c[t] * (1 + pt_mult * sig[t]), c[t] * (1 - sl_mult * sig[t])
        label = float(c[t + horizon] > c[t])
        for j in range(t + 1, t + horizon + 1):
            hit_up, hit_dn = h[j] >= up, l[j] <= dn
            if hit_up and hit_dn:  # ambiguous bar: assume the worse outcome
                label = 0.0
                break
            if hit_up:
                label = 1.0
                break
            if hit_dn:
                label = 0.0
                break
        out[t] = label
    return pd.Series(out, index=df.index)


def excess_forward_return(close: pd.Series, bench_close: pd.Series, horizon: int) -> pd.Series:
    """Forward return in excess of the benchmark over the same window."""
    b = bench_close.reindex(close.index).ffill(limit=3)
    return forward_return(close, horizon) - forward_return(b, horizon)


def make_labels(df: pd.DataFrame, horizon: int, method: str = "fixed_horizon",
                threshold: float = 0.0, bench_close: pd.Series | None = None) -> pd.Series:
    """Binary targets. With ``bench_close`` the target is *outperforming the
    benchmark* (market-relative), which removes the market-wide component
    that dominates short-horizon direction and is close to unpredictable."""
    if bench_close is not None:
        fwd = excess_forward_return(df["close"], bench_close, horizon)
        return (fwd > threshold).astype(float).where(fwd.notna())
    if method == "triple_barrier":
        vol = np.log(df["close"]).diff().ewm(alpha=0.06, adjust=False, min_periods=20).std()
        return triple_barrier_labels(df, horizon, vol)
    return fixed_horizon_labels(df["close"], horizon, threshold)
