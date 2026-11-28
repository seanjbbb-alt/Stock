"""Direction model and purged walk-forward validation.

Model choice follows Gu, Kelly & Xiu (2020, RFS) "Empirical Asset Pricing via
Machine Learning": shallow tree ensembles and small neural nets beat linear
models because they capture interactions (e.g. momentum works differently in
high- vs low-volatility regimes), but heavy regularisation is essential at
financial signal-to-noise ratios. We blend a depth-3 gradient-boosted tree
model with a strongly regularised logistic regression.

Validation follows López de Prado (2018): walk-forward folds with a purge /
embargo equal to the label horizon, so overlapping labels can't leak test
information into training. Every prediction reported in the backtest is
genuinely out-of-sample.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import Settings
from .metrics import classification_summary

CS_RANK_FEATURES = ["ret_21", "ret_63", "mom_12_1", "rsi_14", "vol_21", "dist_52w_high",
                    "rel_str_63", "sent_decay", "knn_fwd", "kalman_snr"]


def _clip(x):
    return np.clip(x, -5, 5)


@dataclass
class Dataset:
    X: pd.DataFrame  # MultiIndex (date, symbol)
    y: pd.Series
    fwd: pd.Series

    @property
    def features(self) -> list[str]:
        return list(self.X.columns)


def assemble(features: dict[str, pd.DataFrame], labels: dict[str, pd.Series],
             fwd: dict[str, pd.Series]) -> Dataset:
    frames, ys, fs = [], [], []
    for sym, f in features.items():
        idx = pd.MultiIndex.from_arrays([f.index, [sym] * len(f)], names=["date", "symbol"])
        frames.append(f.set_axis(idx))
        ys.append(labels[sym].reindex(f.index).set_axis(idx))
        fs.append(fwd[sym].reindex(f.index).set_axis(idx))
    X = pd.concat(frames).sort_index()
    y = pd.concat(ys).reindex(X.index)
    fw = pd.concat(fs).reindex(X.index)
    if len(features) >= 3:
        for col in CS_RANK_FEATURES:
            if col in X.columns and X[col].notna().any():
                X[f"cs_rank_{col}"] = X[col].groupby(level="date").rank(pct=True)
    X = X.loc[:, X.notna().any()]
    return Dataset(X=X, y=y, fwd=fw)


class DirectionModel:
    """Blend of gradient-boosted trees and regularised logistic regression."""

    def __init__(self, random_state: int = 7, tree_weight: float = 0.6):
        self.random_state = random_state
        self.tree_weight = tree_weight
        self.features: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DirectionModel":
        self.features = list(X.columns)
        Xv, yv = X.to_numpy(float), y.to_numpy(float)
        self.tree = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.03, max_iter=300, min_samples_leaf=200,
            l2_regularization=1.0, max_features=0.5, early_stopping=False,
            random_state=self.random_state)
        self.tree.fit(Xv, yv)
        self.linear = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("clip", FunctionTransformer(_clip)),
            ("lr", LogisticRegression(C=0.02, max_iter=3000)),
        ])
        self.linear.fit(Xv, yv)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xv = X.reindex(columns=self.features).to_numpy(float)
        pt = self.tree.predict_proba(Xv)[:, 1]
        pl = self.linear.predict_proba(Xv)[:, 1]
        return self.tree_weight * pt + (1 - self.tree_weight) * pl

    def explain(self, x_row: pd.DataFrame, top: int = 8) -> list[dict]:
        """Signed contributions (log-odds) from the linear component — a
        transparent view of what pushed the forecast up or down."""
        Xv = x_row.reindex(columns=self.features).to_numpy(float)
        z = self.linear[:-1].transform(Xv)[0]
        coef = self.linear[-1].coef_[0]
        contrib = z * coef
        order = np.argsort(-np.abs(contrib))[:top]
        return [{"feature": self.features[i], "value": float(Xv[0, i]),
                 "contribution": float(contrib[i])} for i in order]


def purged_walk_forward(dates: pd.DatetimeIndex, n_splits: int, min_train: int, embargo: int):
    """Yield (train_dates, test_dates). Train dates end ``embargo`` sessions
    before each test block, removing label overlap."""
    dates = pd.DatetimeIndex(sorted(dates.unique()))
    n = len(dates)
    if n < min_train + n_splits * 20:
        min_train = max(int(n * 0.4), 60)
    bounds = np.linspace(min_train, n, n_splits + 1).astype(int)
    for k in range(n_splits):
        start, stop = bounds[k], bounds[k + 1]
        if stop <= start:
            continue
        train_end = start - embargo
        if train_end < 60:
            continue
        yield dates[:train_end], dates[start:stop]


@dataclass
class WalkForwardResult:
    oos: pd.DataFrame  # index (date, symbol); columns prob, y, fwd, fold
    metrics: dict
    per_symbol: dict[str, dict]
    folds: list[dict] = field(default_factory=list)
    importance: pd.Series | None = None


def walk_forward(ds: Dataset, settings: Settings, importance: bool = False,
                 progress=None) -> WalkForwardResult:
    dates = ds.X.index.get_level_values("date")
    labeled = ds.y.notna().to_numpy()
    preds, folds = [], []
    splits = list(purged_walk_forward(pd.DatetimeIndex(dates), settings.n_splits,
                                      settings.min_train_days, settings.horizon))
    last_model, last_test = None, None
    for k, (train_d, test_d) in enumerate(splits):
        tr = dates.isin(train_d) & labeled
        te = dates.isin(test_d)
        if tr.sum() < 200 or te.sum() == 0:
            continue
        model = DirectionModel(settings.random_state).fit(ds.X[tr], ds.y[tr])
        prob = model.predict_proba(ds.X[te])
        part = pd.DataFrame({"prob": prob, "y": ds.y[te].to_numpy(), "fwd": ds.fwd[te].to_numpy(),
                             "fold": k}, index=ds.X.index[te])
        preds.append(part)
        m = classification_summary(part["y"], part["prob"], part["fwd"])
        folds.append({"fold": k, "train_start": train_d[0], "train_end": train_d[-1],
                      "test_start": test_d[0], "test_end": test_d[-1], **m})
        last_model, last_test = model, te
        if progress:
            progress((k + 1) / len(splits))
    if not preds:
        raise ValueError("not enough history for walk-forward validation")
    oos = pd.concat(preds).sort_index()
    metrics = classification_summary(oos["y"], oos["prob"], oos["fwd"])
    per_symbol = {sym: classification_summary(g["y"], g["prob"], g["fwd"])
                  for sym, g in oos.groupby(level="symbol")}
    imp = None
    if importance and last_model is not None:
        imp = permutation_importance(last_model, ds.X[last_test], ds.y[last_test], settings.random_state)
    return WalkForwardResult(oos=oos, metrics=metrics, per_symbol=per_symbol, folds=folds, importance=imp)


def permutation_importance(model: DirectionModel, X: pd.DataFrame, y: pd.Series,
                           seed: int = 0, max_rows: int = 6000) -> pd.Series:
    ok = y.notna().to_numpy()
    X, y = X[ok], y[ok]
    if len(X) > max_rows:
        X, y = X.iloc[-max_rows:], y.iloc[-max_rows:]
    if y.nunique() < 2:
        return pd.Series(dtype=float)
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X))
    out = {}
    for col in X.columns:
        Xp = X.copy()
        Xp[col] = rng.permutation(Xp[col].to_numpy())
        out[col] = base - roc_auc_score(y, model.predict_proba(Xp))
    return pd.Series(out).sort_values(ascending=False)


def fit_final(ds: Dataset, settings: Settings) -> DirectionModel:
    ok = ds.y.notna()
    return DirectionModel(settings.random_state).fit(ds.X[ok], ds.y[ok])
