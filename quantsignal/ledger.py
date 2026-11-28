"""Prediction ledger and live scorecard — the only truly out-of-sample test.

Every run appends its forecasts (one row per symbol and as-of date) to
``predictions.csv``. Once ``horizon`` sessions have passed, ``score()``
compares them with what actually happened: hit rate, AUC, Brier score,
calibration, and the realised return of BUY signals versus everything
else. If the live numbers fall well short of the backtest, the backtest
was too optimistic and the strategy should not be scaled up.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Settings
from .metrics import classification_summary, reliability_table

COLUMNS = ["run_time", "as_of", "symbol", "horizon", "prob_model", "prob_final", "close",
           "recommendation", "tradable", "data_source", "backtest_precision", "backtest_auc"]
BUY_SIGNALS = {"BUY", "STRONG BUY"}


def ledger_path(settings: Settings):
    return settings.ensure_cache_dir() / "predictions.csv"


def load(settings: Settings) -> pd.DataFrame:
    path = ledger_path(settings)
    if not path.is_file():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    df["as_of"] = pd.to_datetime(df["as_of"])
    return df


def record(universe, settings: Settings) -> int:
    """Append the latest forecast for each analysed symbol. Re-running on the
    same as-of date replaces that day's row, so the ledger holds one
    forecast per symbol, date and horizon."""
    if universe is None or not universe.analyses:
        return 0
    wf = universe.wf
    now = pd.Timestamp.now(tz="UTC").isoformat()
    rows = []
    for a in universe.analyses.values():
        rows.append({
            "run_time": now, "as_of": pd.Timestamp(a.last_date).normalize(), "symbol": a.symbol,
            "horizon": settings.horizon, "prob_model": round(a.prob_model, 6),
            "prob_final": round(a.prob_final, 6), "close": a.last_close,
            "recommendation": a.recommendation, "tradable": bool(a.tradable),
            "data_source": settings.data_source,
            "backtest_precision": (wf.metrics.get("precision_at_55") if wf else np.nan),
            "backtest_auc": (wf.metrics.get("auc_folds") if wf else np.nan),
        })
    new = pd.DataFrame(rows, columns=COLUMNS)
    old = load(settings)
    both = pd.concat([old, new], ignore_index=True) if len(old) else new
    both["as_of"] = pd.to_datetime(both["as_of"])
    both = both.drop_duplicates(subset=["as_of", "symbol", "horizon"], keep="last")
    both.sort_values(["as_of", "symbol"]).to_csv(ledger_path(settings), index=False)
    return len(new)


@dataclass
class Scorecard:
    matured: pd.DataFrame
    pending: pd.DataFrame
    metrics: dict
    per_symbol: pd.DataFrame
    reliability: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def score(settings: Settings, price_fn) -> Scorecard:
    """Grade every forecast whose horizon has elapsed."""
    led = load(settings)
    empty = Scorecard(pd.DataFrame(), led, {"n": 0}, pd.DataFrame(), pd.DataFrame())
    if led.empty:
        empty.notes.append("No forecasts recorded yet — run `scan` or `trade` daily to build a track record.")
        return empty
    matured, pending, notes = [], [], []
    for sym, rows in led.groupby("symbol"):
        try:
            px = price_fn(sym)
        except Exception as exc:  # keep grading the rest
            notes.append(f"{sym}: no prices ({exc})")
            pending.append(rows)
            continue
        close = px["close"]
        for _, r in rows.iterrows():
            i = close.index.searchsorted(pd.Timestamp(r["as_of"]))
            h = int(r["horizon"])
            if i >= len(close) or close.index[i] != pd.Timestamp(r["as_of"]) or i + h >= len(close):
                pending.append(r.to_frame().T)
                continue
            fwd = float(close.iloc[i + h] / close.iloc[i] - 1)
            matured.append({**r.to_dict(), "resolved_on": close.index[i + h], "fwd_return": fwd,
                            "went_up": float(fwd > 0)})
    pend = pd.concat(pending, ignore_index=True) if pending else pd.DataFrame(columns=COLUMNS)
    if not matured:
        empty.pending = pend
        empty.notes = notes + [f"{len(pend)} forecast(s) waiting for their horizon to pass."]
        return empty
    m = pd.DataFrame(matured)
    p = m["prob_final"].astype(float).to_numpy()
    y = m["went_up"].to_numpy()
    metrics = classification_summary(y, p, m["fwd_return"].to_numpy()) if len(np.unique(y)) > 1 else {"n": len(m)}
    metrics["n"] = len(m)
    metrics["hit_rate"] = float(((p > 0.5) == (y == 1)).mean())
    buys = m[m["recommendation"].isin(BUY_SIGNALS)]
    metrics["buy_signals"] = len(buys)
    metrics["buy_hit_rate"] = float((buys["fwd_return"] > 0).mean()) if len(buys) else float("nan")
    metrics["buy_avg_return"] = float(buys["fwd_return"].mean()) if len(buys) else float("nan")
    metrics["all_avg_return"] = float(m["fwd_return"].mean())
    tradable_buys = buys[buys["tradable"].astype(str).str.lower() == "true"]
    metrics["tradable_buy_signals"] = len(tradable_buys)
    metrics["tradable_buy_avg_return"] = (float(tradable_buys["fwd_return"].mean())
                                          if len(tradable_buys) else float("nan"))
    metrics["backtest_precision"] = float(pd.to_numeric(m["backtest_precision"], errors="coerce").mean())
    metrics["backtest_auc"] = float(pd.to_numeric(m["backtest_auc"], errors="coerce").mean())
    if len(m) < 100:
        notes.append(f"Only {len(m)} graded forecasts: live statistics are still very noisy "
                     "(the standard error of a hit rate is about ±{:.0%}).".format(0.5 / max(len(m), 1) ** 0.5))
    per_symbol = (m.groupby("symbol").agg(n=("went_up", "size"),
                                          hit_rate=("went_up", lambda s: float(((m.loc[s.index, "prob_final"] > 0.5)
                                                                                == (s == 1)).mean())),
                                          avg_return=("fwd_return", "mean"),
                                          avg_prob=("prob_final", "mean"))
                  .reset_index())
    return Scorecard(matured=m.sort_values("as_of"), pending=pend, metrics=metrics, per_symbol=per_symbol,
                     reliability=reliability_table(p, y, bins=min(10, max(2, len(m) // 20))), notes=notes)
