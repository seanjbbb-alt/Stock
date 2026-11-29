"""Sequence models of the return path.

1. Streaks — signed length of the current run of up/down closes.
2. Markov chains (order 1 and 2) over volatility-scaled return states,
   re-estimated every day on a trailing window: P(next state | recent states).
3. Wald–Wolfowitz runs test — is the up/down sequence less random than chance?
4. Analog / nearest-neighbour forecasting — find past return sequences most
   similar in shape to the latest one and average what happened next
   (the "method of analogues", Lorenz 1969; applied to markets by e.g.
   Fernández-Rodríguez et al. 1999).

Every estimate uses only transitions/outcomes fully observed by date t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .quant import ewma_vol, log_returns


def streaks(r: pd.Series) -> pd.Series:
    sign = np.sign(r.fillna(0).to_numpy())
    out = np.zeros(len(sign))
    for i in range(len(sign)):
        if sign[i] == 0:
            out[i] = 0
        elif i > 0 and np.sign(out[i - 1]) == sign[i]:
            out[i] = out[i - 1] + sign[i]
        else:
            out[i] = sign[i]
    return pd.Series(out, index=r.index)


def discretize(r: pd.Series, vol: pd.Series, edges: tuple[float, ...]) -> np.ndarray:
    """Map returns to states by their size in units of (yesterday's) volatility."""
    z = (r / vol.shift(1)).to_numpy()
    states = np.digitize(z, edges).astype(float)
    states[np.isnan(z)] = np.nan
    return states


def markov_features(states: np.ndarray, n_states: int, order: int = 1, window: int = 252,
                    alpha: float = 1.0, prefix: str = "mc") -> pd.DataFrame:
    """Rolling order-k Markov chain. Returns P(up), P(down), expected next
    state (centred) and the entropy of the predictive distribution."""
    n = len(states)
    n_ctx = n_states ** order
    ctx = np.full(n, -1, dtype=int)  # context id ending at t
    for t in range(order - 1, n):
        seg = states[t - order + 1:t + 1]
        if not np.isnan(seg).any():
            ctx[t] = int(sum(int(s) * n_states ** i for i, s in enumerate(seg[::-1])))
    # transition observed at t: ctx[t-1] -> states[t]
    trans = np.zeros((n, n_ctx * n_states))
    for t in range(1, n):
        if ctx[t - 1] >= 0 and not np.isnan(states[t]):
            trans[t, ctx[t - 1] * n_states + int(states[t])] = 1.0
    cs = np.cumsum(trans, axis=0)
    lagged = np.vstack([np.zeros((window, trans.shape[1])), cs[:-window]]) if n > window else np.zeros_like(cs)
    counts = cs - lagged  # transitions in (t-window, t]
    mid = (n_states - 1) / 2
    centers = np.arange(n_states) - mid
    up_mask, down_mask = centers > 0, centers < 0
    p_up = np.full(n, np.nan)
    p_down = np.full(n, np.nan)
    expect = np.full(n, np.nan)
    ent = np.full(n, np.nan)
    min_obs = max(30, window // 4)
    total = counts.sum(axis=1)
    for t in range(n):
        if ctx[t] < 0 or total[t] < min_obs:
            continue
        row = counts[t, ctx[t] * n_states:(ctx[t] + 1) * n_states]
        p = (row + alpha) / (row.sum() + alpha * n_states)
        p_up[t], p_down[t] = p[up_mask].sum(), p[down_mask].sum()
        expect[t] = float(p @ centers)
        ent[t] = float(-(p * np.log(p)).sum() / np.log(n_states))
    return pd.DataFrame({f"{prefix}_p_up": p_up, f"{prefix}_p_down": p_down,
                         f"{prefix}_expect": expect, f"{prefix}_entropy": ent})


def runs_test_z(r: pd.Series, window: int = 63) -> pd.Series:
    up = (r > 0).astype(float).where(r.notna())
    change = (up != up.shift(1)).astype(float).where(up.notna() & up.shift(1).notna())
    runs = 1 + change.rolling(window - 1).sum()
    n1 = up.rolling(window).sum()
    n2 = window - n1
    nn = float(window)
    mu = 2 * n1 * n2 / nn + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - nn) / (nn ** 2 * (nn - 1))
    return (runs - mu) / np.sqrt(var.where(var > 0))


def analog_forecast(r: pd.Series, horizon: int, m: int = 10, k: int = 25,
                    max_history: int = 1500, min_history: int = 250) -> pd.DataFrame:
    """k-nearest-neighbour analog forecast of the next ``horizon``-day return."""
    v = r.fillna(0).to_numpy(float)
    n = len(v)
    knn_mean = np.full(n, np.nan)
    knn_up = np.full(n, np.nan)
    knn_sim = np.full(n, np.nan)
    if n < m + horizon + min_history:
        return pd.DataFrame({"knn_fwd": knn_mean, "knn_p_up": knn_up, "knn_sim": knn_sim}, index=r.index)
    win = sliding_window_view(v, m)  # row j ends at j+m-1
    z = win - win.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    z = np.divide(z, norm, out=np.zeros_like(z), where=norm > 0)
    csum = np.concatenate([[0.0], np.cumsum(v)])
    end = np.arange(len(win)) + m - 1  # end index of each window
    fwd = np.full(len(win), np.nan)
    ok = end + horizon < n
    fwd[ok] = csum[end[ok] + horizon + 1] - csum[end[ok] + 1]  # sum r[end+1 .. end+h]
    fwd_scale = pd.Series(fwd).rolling(500, min_periods=100).std().to_numpy()
    for i in range(len(win)):
        t = end[i]
        last = i - horizon  # windows whose forward outcome is known at t
        first = max(0, last - max_history)
        if last - first < min_history:
            continue
        sims = z[first:last + 1] @ z[i]
        kk = min(k, len(sims))
        top = np.argpartition(-sims, kk - 1)[:kk]
        outcomes = fwd[first:last + 1][top]
        scale = fwd_scale[last] if np.isfinite(fwd_scale[last]) and fwd_scale[last] > 0 else np.nanstd(outcomes)
        knn_mean[t] = np.mean(outcomes) / (scale or 1.0)
        knn_up[t] = np.mean(outcomes > 0)
        knn_sim[t] = np.mean(sims[top])
    return pd.DataFrame({"knn_fwd": knn_mean, "knn_p_up": knn_up, "knn_sim": knn_sim}, index=r.index)


def sequence_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    r = log_returns(df["close"])
    vol = ewma_vol(r)
    f = pd.DataFrame(index=df.index)
    f["streak"] = streaks(r)
    s5 = discretize(r, vol, (-1.0, -0.25, 0.25, 1.0))  # 5 states: big down … big up
    s3 = discretize(r, vol, (-0.3, 0.3))  # 3 states: down / flat / up
    mc1 = markov_features(s5, 5, order=1, window=504, prefix="mc1")
    mc2 = markov_features(s3, 3, order=2, window=504, prefix="mc2")
    mc1.index = mc2.index = df.index
    f = f.join(mc1).join(mc2)
    f["runs_z"] = runs_test_z(r, 63)
    f = f.join(analog_forecast(r, horizon))
    return f
