"""Cost-aware event backtest driven by out-of-sample probabilities.

Execution model (default ``next_open``): a signal computed after the close of
day t is filled at the *open* of t+1, paying commission + slippage on every
change in exposure. The overnight gap from close t to open t+1 is held at
the old exposure. This is the same timing the live trader uses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Settings
from .features.quant import ewma_vol, log_returns
from .metrics import alpha_beta, performance_summary
from .risk import position_size


@dataclass
class BacktestResult:
    returns: pd.Series
    equity: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict
    benchmark_returns: pd.Series
    benchmark_equity: pd.Series
    benchmark_metrics: dict


def annualized_vol(df: pd.DataFrame) -> pd.Series:
    return ewma_vol(log_returns(df["close"])) * np.sqrt(252)


def simulate_positions(prob: pd.Series, df: pd.DataFrame, settings: Settings,
                       execution: str = "next_open") -> tuple[pd.Series, pd.DataFrame]:
    """Turn probabilities into sleeve positions with hysteresis; size is fixed
    at entry (like a bracket order) using vol targeting and a fractional-Kelly
    cap learned only from trades already closed (no lookahead)."""
    idx = prob.index
    p = prob.to_numpy(float)
    vol = annualized_vol(df).reindex(idx).to_numpy()
    opens = df["open"].reindex(df.index)
    close = df["close"].to_numpy()
    full_idx = df.index
    loc = full_idx.get_indexer(idx)
    n = len(idx)
    pos = np.zeros(n)
    state, size = 0, 0.0
    trades: list[dict] = []
    entry: dict | None = None
    closed_rets: list[float] = []

    def fill_price(t: int) -> tuple[pd.Timestamp, float]:
        j = loc[t]
        if execution == "next_open" and j + 1 < len(full_idx):
            return full_idx[j + 1], float(opens.iloc[j + 1])
        return full_idx[j], float(close[j])

    for t in range(n):
        pt = p[t]
        if np.isfinite(pt):
            want_exit = (state == 1 and pt < settings.p_exit) or \
                        (state == -1 and (1 - pt) < settings.p_exit)
            if want_exit and entry is not None:
                d, px = fill_price(t)
                ret = state * (px / entry["entry_price"] - 1) - settings.round_trip_cost
                trades.append({**entry, "exit_date": d, "exit_price": px, "return": ret, "open": False})
                closed_rets.append(ret)
                state, size, entry = 0, 0.0, None
            if state == 0:
                side = 1 if pt >= settings.p_enter else (
                    -1 if settings.allow_short and pt <= 1 - settings.p_enter else 0)
                if side != 0:
                    wins = [r for r in closed_rets if r > 0]
                    losses = [-r for r in closed_rets if r < 0]
                    aw = float(np.mean(wins)) if len(wins) >= 5 and len(losses) >= 5 else None
                    al = float(np.mean(losses)) if aw is not None else None
                    size = position_size(pt, vol[t], settings, side=side, avg_win=aw, avg_loss=al)
                    if size > 0:
                        state = side
                        d, px = fill_price(t)
                        entry = {"side": side, "signal_date": idx[t], "entry_date": d,
                                 "entry_price": px, "size": size, "prob": pt}
        pos[t] = state * size
    if entry is not None:
        px = float(close[loc[-1]])
        trades.append({**entry, "exit_date": full_idx[loc[-1]], "exit_price": px,
                       "return": entry["side"] * (px / entry["entry_price"] - 1) - settings.one_way_cost,
                       "open": True})
    tr = pd.DataFrame(trades)
    if not tr.empty:
        tr["hold_days"] = [max(1, len(full_idx[(full_idx >= a) & (full_idx <= b)]) - 1)
                           for a, b in zip(tr["entry_date"], tr["exit_date"])]
    return pd.Series(pos, index=idx), tr


def returns_from_weights(W: pd.DataFrame, prices: dict[str, pd.DataFrame], cost: float,
                         execution: str = "next_open") -> tuple[pd.Series, pd.Series]:
    """Portfolio returns for a weights matrix (dates × symbols)."""
    idx = W.index
    on = pd.DataFrame({s: (prices[s]["open"] / prices[s]["close"].shift(1) - 1) for s in W.columns}).reindex(idx).fillna(0.0)
    intra = pd.DataFrame({s: (prices[s]["close"] / prices[s]["open"] - 1) for s in W.columns}).reindex(idx).fillna(0.0)
    cc = pd.DataFrame({s: prices[s]["close"].pct_change() for s in W.columns}).reindex(idx).fillna(0.0)
    W1 = W.shift(1).fillna(0.0)
    W2 = W.shift(2).fillna(0.0)
    if execution == "close":
        gross = (W1 * cc).sum(axis=1)
        turnover = (W - W1).abs().sum(axis=1)
    else:
        gross = (1 + (W2 * on).sum(axis=1)) * (1 + (W1 * intra).sum(axis=1)) - 1
        turnover = (W1 - W2).abs().sum(axis=1)
    return gross - cost * turnover, turnover


def trade_stats(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return {"n_trades": 0, "hit_rate": float("nan"), "avg_win": float("nan"),
                "avg_loss": float("nan"), "payoff_ratio": float("nan"),
                "profit_factor": float("nan"), "avg_hold_days": float("nan")}
    r = trades["return"]
    wins, losses = r[r > 0], -r[r < 0]
    return {
        "n_trades": int(len(r)),
        "hit_rate": float((r > 0).mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "payoff_ratio": float(wins.mean() / losses.mean()) if len(wins) and len(losses) else float("nan"),
        "profit_factor": float(wins.sum() / losses.sum()) if losses.sum() > 0 else float("inf"),
        "avg_hold_days": float(trades["hold_days"].mean()) if "hold_days" in trades else float("nan"),
    }


def run_backtest(df: pd.DataFrame, prob: pd.Series, settings: Settings,
                 execution: str = "next_open", symbol: str = "asset") -> BacktestResult:
    prob = prob.dropna()
    prob = prob[prob.index.isin(df.index)]
    if prob.empty:
        raise ValueError("no out-of-sample probabilities to backtest")
    pos, trades = simulate_positions(prob, df, settings, execution)
    W = pos.to_frame(symbol)
    rets, turnover = returns_from_weights(W, {symbol: df}, settings.one_way_cost, execution)
    bench_W = pd.DataFrame({symbol: 1.0}, index=W.index)
    bench, _ = returns_from_weights(bench_W, {symbol: df}, 0.0, execution)
    metrics = performance_summary(rets, pos, n_trials=settings.n_trials)
    metrics |= trade_stats(trades)
    metrics |= alpha_beta(rets, bench)
    metrics["turnover_per_year"] = float(turnover.mean() * 252)
    bmetrics = performance_summary(bench, n_trials=1)
    return BacktestResult(returns=rets, equity=(1 + rets).cumprod(), weights=W, trades=trades,
                          metrics=metrics, benchmark_returns=bench,
                          benchmark_equity=(1 + bench).cumprod(), benchmark_metrics=bmetrics)


def portfolio_backtest(prices: dict[str, pd.DataFrame], probs: dict[str, pd.Series],
                       settings: Settings, execution: str = "next_open") -> BacktestResult:
    """Multi-symbol portfolio using the live allocation rule: each symbol's
    sleeve position × max_position_pct, scaled down to max_gross_exposure."""
    sleeves, all_trades = {}, []
    for sym, p in probs.items():
        p = p.dropna()
        if p.empty or sym not in prices:
            continue
        pos, tr = simulate_positions(p, prices[sym], settings, execution)
        sleeves[sym] = pos
        if not tr.empty:
            all_trades.append(tr.assign(symbol=sym))
    if not sleeves:
        raise ValueError("nothing to backtest")
    W = pd.DataFrame(sleeves).sort_index().fillna(0.0) * settings.max_position_pct
    gross = W.abs().sum(axis=1)
    scale = np.minimum(1.0, settings.max_gross_exposure / gross.replace(0, np.nan)).fillna(1.0)
    W = W.mul(scale, axis=0)
    rets, turnover = returns_from_weights(W, prices, settings.one_way_cost, execution)
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    metrics = performance_summary(rets, W.abs().sum(axis=1), n_trials=settings.n_trials)
    metrics |= trade_stats(trades)
    metrics["turnover_per_year"] = float(turnover.mean() * 252)
    ew = pd.DataFrame(1.0 / W.shape[1], index=W.index, columns=W.columns)
    bench, _ = returns_from_weights(ew, prices, 0.0, execution)
    metrics |= alpha_beta(rets, bench)
    return BacktestResult(returns=rets, equity=(1 + rets).cumprod(), weights=W, trades=trades,
                          metrics=metrics, benchmark_returns=bench,
                          benchmark_equity=(1 + bench).cumprod(),
                          benchmark_metrics=performance_summary(bench))
