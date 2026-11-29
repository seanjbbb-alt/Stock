"""Research Lab: measure which feature families actually predict, on *your*
symbols, with honest statistics.

For a universe of symbols it runs purged walk-forward validation for:

- **All features** (baseline);
- **Without <family>** — drop one family. If out-of-sample AUC falls
  reliably, the family adds information the others don't have;
- **Only <family>** — the family alone. AUC reliably above 0.5 means it has
  standalone predictive power.

Uncertainty comes from a paired *moving-block bootstrap* over dates (blocks
of 21 sessions keep the autocorrelation and the cross-sectional correlation
between stocks intact), so ΔAUC gets a confidence interval rather than a
point estimate. AUC is computed on predictions rank-normalised within each
walk-forward fold, so folds with different probability scales pool cleanly.
Each experiment is also backtested after costs; Deflated Sharpe Ratios use
the total number of experiments as the trial count, because running many
variants and picking the best is exactly the multiple-testing problem
(Bailey & López de Prado 2014; Harvey, Liu & Zhu 2016).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .backtest import portfolio_backtest
from .config import Settings
from .model import Dataset, walk_forward

FAMILY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Fibonacci", ("fib_",)),
    ("Sequences (Markov, analog, runs)", ("mc1_", "mc2_", "knn_", "runs_z", "streak")),
    ("HMM regimes", ("hmm_", "mkt_hmm_")),
    ("Quant math", ("hurst_", "vr_", "autocorr_", "zscore_", "vol_21", "vol_ratio", "vol_of_vol",
                    "ewma_vol", "downside_vol", "skew_", "kurt_", "perm_entropy", "amihud_", "kalman_")),
    ("Market context", ("beta_", "corr_", "rel_str_", "mkt_", "idio_vol")),
    ("Earnings & analysts", ("earn_", "days_since_earn", "analyst_")),
    ("News sentiment", ("sent_", "news_")),
    ("Cross-sectional ranks", ("cs_rank_",)),
]
DEFAULT_FAMILY = "Momentum & technical"


def family_of(column: str) -> str:
    for name, prefixes in FAMILY_RULES:
        if column.startswith(prefixes):
            return name
    return DEFAULT_FAMILY


def families(columns: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c in columns:
        out.setdefault(family_of(c), []).append(c)
    return out


def _fold_ranks(oos: pd.DataFrame, col: str = "prob_raw") -> np.ndarray:
    """Within-fold percentile ranks of the predictions."""
    return oos.groupby("fold")[col].rank(pct=True).to_numpy()


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _block_samples(dates: np.ndarray, n_boot: int, block: int, seed: int):
    """Row-index samples for a moving-block bootstrap over unique dates."""
    udates, inv = np.unique(dates, return_inverse=True)
    rows_by_date = [np.flatnonzero(inv == i) for i in range(len(udates))]
    nd = len(udates)
    block = max(1, min(block, nd))
    n_blocks = math.ceil(nd / block)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        starts = rng.integers(0, nd - block + 1, n_blocks)
        picked = np.concatenate([np.arange(s, s + block) for s in starts])[:nd]
        yield np.concatenate([rows_by_date[d] for d in picked])


def auc_confidence(oos: pd.DataFrame, n_boot: int = 200, block: int = 21, seed: int = 0) -> tuple[float, float, float]:
    """AUC of within-fold-ranked predictions with a moving-block bootstrap
    90% interval over dates. Returns (auc, low, high)."""
    df = oos.dropna(subset=["y"])
    if df.empty or df["y"].nunique() < 2:
        return float("nan"), float("nan"), float("nan")
    score = _fold_ranks(df, "prob_raw" if "prob_raw" in df else "prob")
    y = df["y"].to_numpy()
    dates = df.index.get_level_values("date").to_numpy()
    boot = np.array([_auc(score[idx], y[idx]) for idx in _block_samples(dates, n_boot, block, seed)])
    lo, hi = np.nanpercentile(boot, [5, 95])
    return _auc(score, y), float(lo), float(hi)


@dataclass
class Experiment:
    name: str
    kind: str  # baseline | without | only
    family: str
    columns: list[str]


@dataclass
class ResearchResult:
    table: pd.DataFrame
    families: dict[str, list[str]]
    n_trials: int
    symbols: list[str]

    def to_markdown(self) -> str:
        cols = ["experiment", "n_features", "auc", "delta_auc", "ci_low", "ci_high", "verdict",
                "sharpe", "alpha_ann", "dsr"]
        t = self.table[cols].copy()
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in t.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                cells.append(f"{v:.3f}" if isinstance(v, float) and np.isfinite(v) else str(v))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)


def build_experiments(columns: list[str], include_only: bool = True) -> list[Experiment]:
    fams = families(columns)
    exps = [Experiment("All features", "baseline", "—", list(columns))]
    for fam, cols in fams.items():
        rest = [c for c in columns if c not in set(cols)]
        if rest:
            exps.append(Experiment(f"Without {fam}", "without", fam, rest))
    if include_only:
        for fam, cols in fams.items():
            exps.append(Experiment(f"Only {fam}", "only", fam, cols))
    return exps


def run_research(ds: Dataset, prices: dict[str, pd.DataFrame], settings: Settings,
                 include_only: bool = True, n_boot: int = 300, block: int = 21,
                 progress=None) -> ResearchResult:
    exps = build_experiments(list(ds.X.columns), include_only)
    n_trials = len(exps)
    s_trials = replace(settings, n_trials=max(settings.n_trials, n_trials))
    results: dict[str, pd.DataFrame] = {}
    rows = []
    for i, ex in enumerate(exps):
        if progress:
            progress(i / len(exps), ex.name)
        wf = walk_forward(ds.subset(ex.columns), s_trials)
        oos = wf.oos.dropna(subset=["y"])
        results[ex.name] = oos
        probs = {sym: g.droplevel("symbol")["prob"] for sym, g in wf.oos.groupby(level="symbol")}
        try:
            bt = portfolio_backtest(prices, probs, s_trials).metrics
        except ValueError:
            bt = {}
        rows.append({"experiment": ex.name, "kind": ex.kind, "family": ex.family,
                     "n_features": len(ex.columns), "auc_folds": wf.metrics.get("auc_folds"),
                     "ic": wf.metrics.get("ic"), "ece": wf.metrics.get("ece"),
                     "precision_at_55": wf.metrics.get("precision_at_55"),
                     "sharpe": bt.get("sharpe"), "alpha_ann": bt.get("alpha_ann"),
                     "alpha_t": bt.get("alpha_t"), "dsr": bt.get("dsr"), "n_trades": bt.get("n_trades")})
    if progress:
        progress(0.97, "Bootstrapping confidence intervals")

    base = results["All features"]
    key = base.index
    y = base["y"].to_numpy()
    dates = key.get_level_values("date").to_numpy()
    scores = {}
    for name, oos in results.items():
        aligned = oos.reindex(key)
        scores[name] = _fold_ranks(aligned)
    samples = list(_block_samples(dates, n_boot, block, settings.random_state))
    boot = {name: np.array([_auc(sc[idx], y[idx]) for idx in samples]) for name, sc in scores.items()}
    for row in rows:
        name = row["experiment"]
        auc = _auc(scores[name], y)
        row["auc"] = auc
        if row["kind"] == "only" or row["kind"] == "baseline":
            dist = boot[name] - 0.5
            row["delta_auc"] = auc - 0.5
        else:
            dist = boot[name] - boot["All features"]
            row["delta_auc"] = auc - _auc(scores["All features"], y)
        lo, hi = np.nanpercentile(dist, [5, 95])
        row["ci_low"], row["ci_high"] = float(lo), float(hi)
        row["p_positive"] = float(np.nanmean(dist > 0))
        row["verdict"] = _verdict(row["kind"], lo, hi)
    t = pd.DataFrame(rows)
    # Baseline first; then the removals that hurt most; then the strongest families alone.
    table = pd.concat([t[t["kind"] == "baseline"],
                       t[t["kind"] == "without"].sort_values("delta_auc"),
                       t[t["kind"] == "only"].sort_values("delta_auc", ascending=False)], ignore_index=True)
    if progress:
        progress(1.0, "Done")
    return ResearchResult(table=table, families=families(list(ds.X.columns)), n_trials=n_trials,
                          symbols=sorted(ds.X.index.get_level_values("symbol").unique()))


def _verdict(kind: str, lo: float, hi: float) -> str:
    if kind == "without":
        if hi < 0:
            return "adds value (removing it hurts)"
        if lo > 0:
            return "hurts (removing it helps)"
        return "inconclusive"
    if lo > 0:
        return "standalone signal" if kind == "only" else "model beats coin-flip"
    if hi < 0:
        return "worse than coin-flip"
    return "no reliable signal"
