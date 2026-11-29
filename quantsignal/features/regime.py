"""Hidden Markov regime model of returns.

Markets alternate between persistent regimes — calm, trending periods and
turbulent, high-volatility ones (Hamilton 1989; Ang & Bekaert 2002;
Guidolin & Timmermann 2008). A Gaussian HMM learns the regimes' mean and
volatility and how sticky they are; the *forward-filtered* probability
P(regime_t | returns up to t) is a causal input to the direction model.
Kritzman, Page & Turkington (2012, FAJ) show regime probabilities of this
kind improve dynamic allocation.

Implementation notes
- EM (Baum-Welch) with forward-backward vectorised as a parallel
  prefix-product scan over the 2×2 transition-emission matrices, so a fit
  costs a few dozen batched matrix products instead of a Python loop per day.
- Causality: parameters are refit every ``refit`` sessions on a trailing
  ``window`` (anchored at the start of the series, warm-started from the
  previous fit); each day's probability uses only parameters fitted on data
  up to that day and a forward (never backward) pass.
- States are ordered by variance: state 0 = calm, state 1 = turbulent.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class HMMParams:
    pi: np.ndarray  # (K,)
    A: np.ndarray  # (K, K) row-stochastic
    mu: np.ndarray  # (K,)
    var: np.ndarray  # (K,)

    def copy(self) -> "HMMParams":
        return HMMParams(self.pi.copy(), self.A.copy(), self.mu.copy(), self.var.copy())


def _init_params(x: np.ndarray, k: int = 2) -> HMMParams:
    v = float(np.var(x)) or 1e-6
    m = float(np.mean(x))
    scales = np.linspace(0.5, 2.0, k)
    A = np.full((k, k), 0.04 / max(k - 1, 1))
    np.fill_diagonal(A, 0.96)
    return HMMParams(np.full(k, 1.0 / k), A, np.full(k, m), v * scales)


def _emissions(x: np.ndarray, mu: np.ndarray, var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian likelihoods scaled so each row's max is 1, plus the log scale."""
    logb = -0.5 * (np.log(2 * math.pi * var)[None, :] + (x[:, None] - mu[None, :]) ** 2 / var[None, :])
    m = logb.max(axis=1, keepdims=True)
    return np.exp(logb - m), m[:, 0]


def _prefix_products(M: np.ndarray) -> np.ndarray:
    """P[t] = M[0] @ M[1] @ … @ M[t] via a Hillis-Steele scan (renormalised)."""
    P = M.copy()
    d = 1
    while d < len(P):
        nxt = P.copy()
        nxt[d:] = P[:-d] @ P[d:]
        nxt /= nxt.max(axis=(1, 2), keepdims=True)
        P = nxt
        d <<= 1
    return P


def _suffix_products(M: np.ndarray) -> np.ndarray:
    """Q[t] = M[t+1] @ … @ M[T-1] (identity for the last t), renormalised."""
    k = M.shape[1]
    Q = np.empty_like(M)
    Q[:-1] = M[1:]
    Q[-1] = np.eye(k)
    d = 1
    while d < len(Q):
        nxt = Q.copy()
        nxt[:-d] = Q[:-d] @ Q[d:]
        nxt /= nxt.max(axis=(1, 2), keepdims=True)
        Q = nxt
        d <<= 1
    return Q


def forward_filter(x: np.ndarray, p: HMMParams):
    """Filtered state probabilities P(s_t | x_0..x_t) and the log-likelihood."""
    k = len(p.pi)
    B, logscale = _emissions(x, p.mu, p.var)
    M = p.A[None, :, :] * B[:, None, :]  # M[t] = A · diag(B[t])
    M[0] = np.eye(k)
    a0 = p.pi * B[0]
    alpha = np.einsum("k,tkj->tj", a0, _prefix_products(M))
    alpha /= alpha.sum(axis=1, keepdims=True)
    c = np.empty(len(x))
    c[0] = a0.sum()
    c[1:] = np.einsum("tk,tkj->tj", alpha[:-1], M[1:]).sum(axis=1)
    loglik = float(np.log(np.maximum(c, 1e-300)).sum() + logscale.sum())
    return alpha, loglik, B, M


def fit_hmm(x: np.ndarray, init: HMMParams | None = None, n_iter: int = 60,
            tol: float = 1e-6) -> HMMParams:
    """Baum-Welch EM. Returns parameters with states sorted by variance."""
    x = np.asarray(x, float)
    p = init.copy() if init is not None else _init_params(x)
    floor = max(float(np.var(x)) * 1e-3, 1e-10)
    prev = -np.inf
    for _ in range(n_iter):
        alpha, ll, B, M = forward_filter(x, p)
        beta = _suffix_products(M).sum(axis=2)
        beta /= beta.sum(axis=1, keepdims=True)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = alpha[:-1, :, None] * p.A[None] * (B[1:] * beta[1:])[:, None, :]
        xi /= xi.sum(axis=(1, 2), keepdims=True)
        w = gamma.sum(axis=0) + 1e-12
        A = xi.sum(axis=0) + 1e-6
        p = HMMParams(pi=gamma[0], A=A / A.sum(axis=1, keepdims=True), mu=gamma.T @ x / w,
                      var=np.maximum((gamma * (x[:, None] - (gamma.T @ x / w)[None, :]) ** 2).sum(axis=0) / w, floor))
        if abs(ll - prev) <= tol * max(abs(ll), 1.0):
            break
        prev = ll
    order = np.argsort(p.var)
    return HMMParams(p.pi[order], p.A[np.ix_(order, order)], p.mu[order], p.var[order])


def regime_features(close: pd.Series, window: int = 504, refit: int = 63,
                    prefix: str = "hmm") -> pd.DataFrame:
    """Causal regime features from a 2-state HMM on daily log returns."""
    cols = [f"{prefix}_p_turb", f"{prefix}_exp_ret", f"{prefix}_persist", f"{prefix}_vol_ratio"]
    out = np.full((len(close), len(cols)), np.nan)
    x = np.log(close.to_numpy(float))
    x = np.diff(x)  # x[i] is the return on session i+1
    n = len(x)
    params = None
    for tau in range(window - 1, n, refit):
        seg = x[tau - window + 1: tau + 1]
        if not np.isfinite(seg).all() or np.std(seg) == 0:
            continue
        params = fit_hmm(seg, params)
        end = min(tau + refit, n)
        alpha, *_ = forward_filter(x[tau - window + 1: end], params)
        alpha = alpha[window - 1:]  # sessions tau .. end-1
        nxt = alpha @ params.A  # next-session state distribution
        sd = float(np.std(seg)) or 1.0
        rows = np.arange(tau, end) + 1  # shift back to the close index
        out[rows, 0] = alpha[:, 1]
        out[rows, 1] = (nxt @ params.mu) / sd
        likely = alpha.argmax(axis=1)
        out[rows, 2] = params.A[likely, likely]
        out[rows, 3] = math.sqrt(params.var[1] / params.var[0])
    return pd.DataFrame(out, index=close.index, columns=cols)


_MARKET_CACHE: dict[tuple, pd.DataFrame] = {}


def market_regime(bench_close: pd.Series) -> pd.DataFrame:
    """Market-level regime features (computed once per benchmark series)."""
    key = (len(bench_close), bench_close.index[0], bench_close.index[-1],
           float(bench_close.iloc[-1]), float(bench_close.sum()))
    if key not in _MARKET_CACHE:
        if len(_MARKET_CACHE) > 16:
            _MARKET_CACHE.clear()
        _MARKET_CACHE[key] = regime_features(bench_close, prefix="mkt_hmm")
    return _MARKET_CACHE[key]
