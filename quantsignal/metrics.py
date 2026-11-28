"""Performance and forecast-quality statistics.

The Probabilistic and Deflated Sharpe Ratios (Bailey & López de Prado 2012,
2014) answer the question that matters: *given the track record length, the
fat tails, and how many strategies were tried, how likely is it that the
true Sharpe ratio is above zero?* Most "amazing" backtests fail this test
(Harvey, Liu & Zhu 2016).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe(returns: pd.Series, periods: int = 252) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * math.sqrt(periods))


def sortino(returns: pd.Series, periods: int = 252) -> float:
    r = pd.Series(returns).dropna()
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean())
    if len(r) < 2 or downside == 0:
        return 0.0
    return float(r.mean() / downside * math.sqrt(periods))


def max_drawdown(equity: pd.Series) -> float:
    e = pd.Series(equity).dropna()
    if e.empty:
        return 0.0
    return float((e / e.cummax() - 1).min())


def probabilistic_sharpe(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true per-period SR > sr_benchmark). Inputs are per-period values."""
    r = pd.Series(returns).dropna()
    n = len(r)
    if n < 10 or r.std() == 0:
        return float("nan")
    sr = r.mean() / r.std()
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def deflated_sharpe(returns: pd.Series, n_trials: int = 1, sr_variance: float | None = None) -> float:
    """PSR against the expected maximum SR of ``n_trials`` unskilled strategies."""
    r = pd.Series(returns).dropna()
    n = len(r)
    if n < 10 or r.std() == 0:
        return float("nan")
    if n_trials <= 1:
        return probabilistic_sharpe(r, 0.0)
    sr = r.mean() / r.std()
    if sr_variance is None:
        skew, kurt = stats.skew(r), stats.kurtosis(r, fisher=False)
        sr_variance = (1 - skew * sr + (kurt - 1) / 4 * sr ** 2) / (n - 1)
    sd = math.sqrt(max(sr_variance, 1e-12))
    sr0 = sd * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
                + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n_trials * math.e)))
    return probabilistic_sharpe(r, sr0)


def alpha_beta(strategy: pd.Series, benchmark: pd.Series, periods: int = 252) -> dict:
    """OLS of strategy on benchmark returns. Positive alpha = timing skill
    beyond simply being exposed to the asset (a long-only strategy on a
    rising asset earns a positive Sharpe with zero skill)."""
    df = pd.concat([pd.Series(strategy), pd.Series(benchmark)], axis=1).dropna()
    if len(df) < 30 or df.iloc[:, 1].var() == 0:
        return {"alpha_ann": float("nan"), "beta": float("nan"), "alpha_t": float("nan")}
    y, x = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = max(len(y) - 2, 1)
    cov = (resid @ resid / dof) * np.linalg.inv(X.T @ X)
    se = math.sqrt(max(cov[0, 0], 1e-18))
    return {"alpha_ann": float(coef[0] * periods), "beta": float(coef[1]),
            "alpha_t": float(coef[0] / se)}


def performance_summary(returns: pd.Series, exposure: pd.Series | None = None,
                        periods: int = 252, n_trials: int = 1) -> dict:
    r = pd.Series(returns).fillna(0.0)
    equity = (1 + r).cumprod()
    years = max(len(r) / periods, 1e-9)
    total = float(equity.iloc[-1] - 1) if len(equity) else 0.0
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if len(equity) and equity.iloc[-1] > 0 else -1.0
    mdd = max_drawdown(equity)
    out = {
        "total_return": total,
        "cagr": cagr,
        "ann_vol": float(r.std() * math.sqrt(periods)),
        "sharpe": sharpe(r, periods),
        "sortino": sortino(r, periods),
        "max_drawdown": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else 0.0,
        "psr": probabilistic_sharpe(r),
        "dsr": deflated_sharpe(r, n_trials),
        "days": int(len(r)),
    }
    if exposure is not None:
        out["avg_exposure"] = float(pd.Series(exposure).abs().mean())
    return out


def reliability_table(prob, y, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of predicted probability vs. realised frequency."""
    p = np.asarray(prob, float)
    t = np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    if len(p) < bins * 5:
        return pd.DataFrame(columns=["mean_pred", "frac_up", "count"])
    order = np.argsort(p, kind="mergesort")
    groups = np.array_split(order, bins)
    return pd.DataFrame({"mean_pred": [p[g].mean() for g in groups],
                         "frac_up": [t[g].mean() for g in groups],
                         "count": [len(g) for g in groups]})


def expected_calibration_error(prob, y, bins: int = 10) -> float:
    tab = reliability_table(prob, y, bins)
    if tab.empty:
        return float("nan")
    w = tab["count"] / tab["count"].sum()
    return float((w * (tab["mean_pred"] - tab["frac_up"]).abs()).sum())


def classification_summary(y: np.ndarray, prob: np.ndarray, fwd: np.ndarray | None = None) -> dict:
    from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

    y = np.asarray(y, float)
    prob = np.clip(np.asarray(prob, float), 1e-6, 1 - 1e-6)
    ok = np.isfinite(y) & np.isfinite(prob)
    y, prob = y[ok], prob[ok]
    out = {"n": int(len(y)), "base_rate": float(y.mean()) if len(y) else float("nan")}
    if len(np.unique(y)) < 2:
        return out | {"auc": float("nan"), "accuracy": float("nan"), "brier": float("nan"),
                      "log_loss": float("nan"), "ic": float("nan")}
    out["auc"] = float(roc_auc_score(y, prob))
    out["accuracy"] = float(accuracy_score(y, prob > 0.5))
    out["brier"] = float(brier_score_loss(y, prob))
    out["log_loss"] = float(log_loss(y, prob, labels=[0, 1]))
    if fwd is not None:
        f = np.asarray(fwd, float)[ok]
        good = np.isfinite(f)
        varies = good.sum() > 10 and np.ptp(prob[good]) > 0 and np.ptp(f[good]) > 0
        out["ic"] = float(stats.spearmanr(prob[good], f[good]).statistic) if varies else float("nan")
    out["ece"] = expected_calibration_error(prob, y)
    # Accuracy on confident calls only (what the trader actually acts on).
    conf = prob >= 0.55
    out["precision_at_55"] = float(y[conf].mean()) if conf.sum() >= 10 else float("nan")
    out["coverage_at_55"] = float(conf.mean())
    return out
