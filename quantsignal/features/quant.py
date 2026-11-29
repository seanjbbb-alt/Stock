"""Quantitative / statistical features: fractal & regime measures,
volatility modelling, a Kalman-filter trend, and market-relative features.

- Hurst exponent (Hurst 1951; Mandelbrot; Lo 1991): H>0.5 trending,
  H<0.5 mean-reverting.
- Variance ratio (Lo & MacKinlay 1988): VR>1 positive serial correlation.
- EWMA volatility (RiskMetrics 1996) & vol-of-vol: volatility clusters
  (Engle 1982; Bollerslev 1986) and volatility-managed exposure improves
  Sharpe ratios (Moreira & Muir 2017).
- Permutation entropy (Bandt & Pompe 2002): how random the recent ordinal
  sequence of returns is.
- Amihud (2002) illiquidity.
- Beta / relative strength vs. the market and the market regime itself.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

TRADING_DAYS = 252


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def ewma_vol(r: pd.Series, lam: float = 0.94) -> pd.Series:
    """Daily EWMA volatility (not annualised)."""
    return np.sqrt((r ** 2).ewm(alpha=1 - lam, adjust=False, min_periods=20).mean())


def rolling_hurst(close: pd.Series, window: int = 128, max_lag: int = 20) -> pd.Series:
    """Hurst exponent from the scaling of lagged price differences,
    std(x[t+τ]-x[t]) ∝ τ^H, fitted on log prices in a trailing window."""
    x = np.log(close.to_numpy(float))
    out = np.full(len(x), np.nan)
    if len(x) < window:
        return pd.Series(out, index=close.index)
    win = sliding_window_view(x, window)
    lags = np.arange(2, max_lag + 1)
    stds = np.empty((win.shape[0], len(lags)))
    for j, lag in enumerate(lags):
        stds[:, j] = np.std(win[:, lag:] - win[:, :-lag], axis=1)
    log_tau = np.log(lags)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_s = np.log(stds)
    lt = log_tau - log_tau.mean()
    slope = ((log_s - log_s.mean(axis=1, keepdims=True)) * lt).sum(axis=1) / (lt ** 2).sum()
    out[window - 1:] = slope
    return pd.Series(out, index=close.index)


def variance_ratio(r: pd.Series, q: int = 5, window: int = 126) -> pd.Series:
    rq = r.rolling(q).sum()
    return rq.rolling(window).var() / (q * r.rolling(window).var()).replace(0, np.nan)


def permutation_entropy(r: pd.Series, order: int = 3, window: int = 63) -> pd.Series:
    """Normalised permutation entropy of the ordinal patterns of returns (0..1)."""
    v = r.to_numpy(float)
    n = len(v)
    n_pat = math.factorial(order)
    out = np.full(n, np.nan)
    if n < order + window:
        return pd.Series(out, index=r.index)
    emb = sliding_window_view(v, order)  # row i covers v[i:i+order]
    valid = ~np.isnan(emb).any(axis=1)
    ranks = np.argsort(np.argsort(np.where(np.isnan(emb), 0, emb), axis=1), axis=1)
    codes = (ranks * (order ** np.arange(order))).sum(axis=1)
    _, pat = np.unique(codes, return_inverse=True)
    onehot = np.zeros((len(pat), max(n_pat, pat.max() + 1)))
    onehot[np.arange(len(pat)), pat] = valid
    cs = np.vstack([np.zeros(onehot.shape[1]), np.cumsum(onehot, axis=0)])
    counts = cs[window:] - cs[:-window]  # windows ending at pattern index window-1..
    tot = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = counts / tot
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1) / np.log(n_pat)
    h[tot[:, 0] < window * 0.8] = np.nan
    # pattern index k ends at v[k+order-1]; windows of patterns ending at k
    end_pos = np.arange(window - 1, len(pat)) + order - 1
    out[end_pos] = h
    return pd.Series(out, index=r.index)


def kalman_trend(close: pd.Series, level_q: float = 0.05, slope_q: float = 0.0005) -> pd.DataFrame:
    """Local-linear-trend Kalman filter on log price. Noise scales adapt to
    the causal EWMA variance, so parameters are scale-free. Returns filtered
    slope (daily drift) and the slope's signal-to-noise ratio."""
    y = np.log(close.to_numpy(float))
    r = np.diff(y, prepend=y[0])
    var = pd.Series(r ** 2).ewm(alpha=0.06, adjust=False).mean().to_numpy()
    var = np.maximum(var, 1e-8)
    n = len(y)
    slope = np.full(n, np.nan)
    snr = np.full(n, np.nan)
    x = np.array([y[0], 0.0])
    P = np.eye(2) * 1e-2
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([1.0, 0.0])
    for t in range(n):
        Q = np.diag([level_q * var[t], slope_q * var[t]])
        R = var[t]
        x = F @ x
        P = F @ P @ F.T + Q
        s = H @ P @ H + R
        k = P @ H / s
        x = x + k * (y[t] - H @ x)
        P = P - np.outer(k, H) @ P
        if t >= 40:
            slope[t] = x[1]
            snr[t] = x[1] / math.sqrt(max(P[1, 1], 1e-12))
    return pd.DataFrame({"kalman_slope": slope, "kalman_snr": snr}, index=close.index)


def quant_features(df: pd.DataFrame) -> pd.DataFrame:
    c, v = df["close"], df["volume"]
    r = log_returns(c)
    f = pd.DataFrame(index=df.index)
    f["hurst_128"] = rolling_hurst(c, 128)
    f["vr_5"] = variance_ratio(r, 5, 126)
    f["autocorr_1"] = r.rolling(63).corr(r.shift(1))
    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["zscore_20"] = (c - sma20) / sd20.replace(0, np.nan)
    sma60, sd60 = c.rolling(60).mean(), c.rolling(60).std()
    f["zscore_60"] = (c - sma60) / sd60.replace(0, np.nan)

    vol21 = r.rolling(21).std() * math.sqrt(TRADING_DAYS)
    vol63 = r.rolling(63).std() * math.sqrt(TRADING_DAYS)
    f["vol_21"] = vol21
    f["vol_ratio"] = vol21 / vol63.replace(0, np.nan)
    f["vol_of_vol"] = vol21.rolling(63).std() / vol21.rolling(63).mean().replace(0, np.nan)
    f["ewma_vol"] = ewma_vol(r) * math.sqrt(TRADING_DAYS)
    down = r.where(r < 0, 0.0)
    f["downside_vol_63"] = np.sqrt((down ** 2).rolling(63).mean() * TRADING_DAYS)
    f["skew_63"] = r.rolling(63).skew()
    f["kurt_63"] = r.rolling(63).kurt()
    f["perm_entropy"] = permutation_entropy(r, 3, 63)
    dollar_vol = (c * v).replace(0, np.nan)
    f["amihud_21"] = np.log1p((r.abs() / dollar_vol * 1e9).rolling(21).mean())
    f = f.join(kalman_trend(c))
    return f


def market_features(df: pd.DataFrame, bench: pd.DataFrame | None) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    if bench is None or bench.empty:
        return f
    bc = bench["close"].reindex(df.index).ffill(limit=3)
    r = log_returns(df["close"])
    br = np.log(bc).diff()
    f["beta_63"] = r.rolling(63).cov(br) / br.rolling(63).var().replace(0, np.nan)
    f["corr_63"] = r.rolling(63).corr(br)
    for n in (5, 21, 63, 126):
        f[f"rel_str_{n}"] = r.rolling(n).sum() - br.rolling(n).sum()
    f["mkt_ret_21"] = br.rolling(21).sum()
    f["mkt_trend_200"] = bc / bc.rolling(200).mean() - 1
    f["mkt_vol_21"] = br.rolling(21).std() * math.sqrt(TRADING_DAYS)
    resid = r - f["beta_63"].shift(1) * br
    f["idio_vol_63"] = resid.rolling(63).std() * math.sqrt(TRADING_DAYS)
    from .regime import market_regime  # local import: regime imports nothing from here
    mkt = market_regime(bench["close"]).reindex(df.index).ffill(limit=3)
    return f.join(mkt[["mkt_hmm_p_turb", "mkt_hmm_exp_ret"]])
