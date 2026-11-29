"""Event-driven backtest that applies the live trader's rules day by day.

Each simulated session runs in four phases:

1. **Open.** Exits decided at the previous close fill at the open. Bracket
   legs that the overnight gap jumped through fill at the open price. New
   entries fill at the open, best probability first, each capped by the
   remaining gross-exposure room (the same greedy rule as
   ``Trader.plan``).
2. **Intraday.** Stop-loss and take-profit legs fill at their prices when the
   bar's low/high crosses them. When both are inside one bar, the stop is
   assumed to fill first (conservative).
3. **Close.** Positions are marked to market and the daily return recorded.
4. **Decide.** With that close's out-of-sample P(up), orders are queued for
   the next open: exit below ``p_exit``; enter at or above ``p_enter`` with
   size = conviction × volatility target, capped by fractional Kelly using
   only trades already closed. Bracket levels use the signal-day close and
   ATR, exactly as the live trader computes them.

Every fill pays commission + slippage. New entries are blocked after a
session that hit the daily-loss limit, mirroring the live kill-switch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Settings
from .features.quant import ewma_vol, log_returns
from .features.technical import atr as atr_series
from .metrics import alpha_beta, performance_summary
from .risk import bracket_prices, position_size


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


@dataclass
class _Position:
    shares: float
    entry_price: float
    stop: float | None
    target: float | None
    entry_date: pd.Timestamp
    signal_date: pd.Timestamp
    weight: float
    prob: float


@dataclass
class _Order:
    weight: float
    stop: float | None
    target: float | None
    signal_date: pd.Timestamp
    prob: float


@dataclass
class _SimResult:
    returns: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    turnover: pd.Series
    blocked_days: int = 0
    extra: dict = field(default_factory=dict)


def _kelly_inputs(closed: list[float]) -> tuple[float | None, float | None]:
    wins = [r for r in closed if r > 0]
    losses = [-r for r in closed if r < 0]
    if len(wins) >= 5 and len(losses) >= 5:
        return float(np.mean(wins)), float(np.mean(losses))
    return None, None


def simulate(prices: dict[str, pd.DataFrame], probs: dict[str, pd.Series], settings: Settings,
             alloc: float, gross_cap: float) -> _SimResult:
    """Run the day-by-day simulation. ``alloc`` is the equity fraction of a
    full-size position (``max_position_pct`` for portfolios, 1.0 for a single
    sleeve); ``gross_cap`` caps total exposure at entry."""
    s = settings
    cost = s.one_way_cost
    syms = [x for x in probs if x in prices and probs[x].dropna().size > 0]
    if not syms:
        raise ValueError("no out-of-sample probabilities to backtest")
    first = min(probs[x].dropna().index.min() for x in syms)
    cal = pd.DatetimeIndex(sorted(set().union(*[prices[x].index[prices[x].index >= first] for x in syms])))
    O = {x: prices[x]["open"].reindex(cal).to_numpy(float) for x in syms}
    H = {x: prices[x]["high"].reindex(cal).to_numpy(float) for x in syms}
    L = {x: prices[x]["low"].reindex(cal).to_numpy(float) for x in syms}
    C = {x: prices[x]["close"].reindex(cal).to_numpy(float) for x in syms}
    P = {x: probs[x].reindex(cal).to_numpy(float) for x in syms}
    V = {x: annualized_vol(prices[x]).reindex(cal).to_numpy(float) for x in syms}
    A = {x: atr_series(prices[x]).reindex(cal).to_numpy(float) for x in syms}
    # Hold-day counts use each symbol's own sessions.
    sess_no = {x: pd.Series(np.arange(len(prices[x])), index=prices[x].index) for x in syms}

    n = len(cal)
    cash = 1.0
    pos: dict[str, _Position] = {}
    pending_buy: dict[str, _Order] = {}
    pending_sell: dict[str, str] = {}
    closed: dict[str, list[float]] = {x: [] for x in syms}
    last_close = {x: np.nan for x in syms}
    trades: list[dict] = []
    rets = np.zeros(n)
    W = np.zeros((n, len(syms)))
    turnover = np.zeros(n)
    prev_equity = 1.0
    blocked = 0

    def exit_position(sym: str, px: float, date: pd.Timestamp, reason: str) -> float:
        nonlocal cash
        p = pos.pop(sym)
        proceeds = p.shares * px * (1 - cost)
        cash += proceeds
        ret = proceeds / (p.shares * p.entry_price * (1 + cost)) - 1
        closed[sym].append(ret)
        sn = sess_no[sym]
        trades.append({"symbol": sym, "signal_date": p.signal_date, "entry_date": p.entry_date,
                       "entry_price": p.entry_price, "exit_date": date, "exit_price": px,
                       "exit_reason": reason, "return": ret, "size": p.weight, "prob": p.prob,
                       "stop": p.stop, "target": p.target, "open": False,
                       "hold_days": int(sn.get(date, 0) - sn.get(p.entry_date, 0))})
        return p.shares * px

    for i, d in enumerate(cal):
        traded = 0.0
        n_orders = 0
        # ---- 1. open: exits first
        for sym in list(pos):
            o = O[sym][i]
            if not np.isfinite(o):
                continue
            if sym in pending_sell:
                traded += exit_position(sym, o, d, pending_sell.pop(sym))
                n_orders += 1
                continue
            p = pos[sym]
            if s.use_bracket_orders and p.stop is not None:
                if o <= p.stop:
                    traded += exit_position(sym, o, d, "stop (gap)")
                elif o >= p.target:
                    traded += exit_position(sym, o, d, "target (gap)")
        held = sum(p.shares * (O[x][i] if np.isfinite(O[x][i]) else last_close[x]) for x, p in pos.items())
        equity_open = cash + held
        room = max(0.0, gross_cap * equity_open - held)
        for sym, order in sorted(pending_buy.items(), key=lambda kv: -kv[1].prob):
            o = O[sym][i]
            if sym in pos or not np.isfinite(o) or n_orders >= s.max_orders_per_cycle:
                continue
            value = min(order.weight * equity_open, room, cash)
            if value <= 1e-6 * equity_open:
                continue
            shares = value / (o * (1 + cost))
            cash -= value
            room -= value
            traded += value
            n_orders += 1
            pos[sym] = _Position(shares, o, order.stop, order.target, d, order.signal_date,
                                 value / equity_open, order.prob)
            if s.use_bracket_orders and order.stop is not None:
                if o <= order.stop:
                    traded += exit_position(sym, o, d, "stop (gap)")
                elif o >= order.target:
                    traded += exit_position(sym, o, d, "target (gap)")
        pending_buy.clear()

        # ---- 2. intraday bracket legs
        if s.use_bracket_orders:
            for sym in list(pos):
                p = pos[sym]
                lo, hi = L[sym][i], H[sym][i]
                if p.stop is None or not np.isfinite(lo):
                    continue
                if lo <= p.stop:
                    traded += exit_position(sym, p.stop, d, "stop")
                elif hi >= p.target:
                    traded += exit_position(sym, p.target, d, "target")

        # ---- 3. close: mark to market
        for sym in syms:
            if np.isfinite(C[sym][i]):
                last_close[sym] = C[sym][i]
        values = {x: p.shares * last_close[x] for x, p in pos.items()}
        equity = cash + sum(values.values())
        rets[i] = equity / prev_equity - 1
        prev_equity = equity
        for j, sym in enumerate(syms):
            W[i, j] = values.get(sym, 0.0) / equity
        turnover[i] = traded / equity

        # ---- 4. decide orders for the next open
        kill = rets[i] <= -s.daily_loss_limit_pct
        blocked += int(kill)
        for sym in syms:
            pt, ct = P[sym][i], C[sym][i]
            if not (np.isfinite(pt) and np.isfinite(ct)):
                continue
            if sym in pos:
                if pt < s.p_exit:
                    pending_sell[sym] = "signal"
            elif pt >= s.p_enter and not kill:
                aw, al = _kelly_inputs(closed[sym])
                size = position_size(pt, V[sym][i], s, avg_win=aw, avg_loss=al)
                if size <= 0:
                    continue
                stop = target = None
                if s.use_bracket_orders and np.isfinite(A[sym][i]) and A[sym][i] > 0:
                    stop, target = bracket_prices(ct, A[sym][i], s)
                pending_buy[sym] = _Order(size * alloc, stop, target, d, pt)

    for sym in list(pos):  # still open at the end: mark at the last close
        p = pos[sym]
        px = last_close[sym]
        sn = sess_no[sym]
        trades.append({"symbol": sym, "signal_date": p.signal_date, "entry_date": p.entry_date,
                       "entry_price": p.entry_price, "exit_date": cal[-1], "exit_price": px,
                       "exit_reason": "open", "return": px * (1 - cost) / (p.entry_price * (1 + cost)) - 1,
                       "size": p.weight, "prob": p.prob, "stop": p.stop, "target": p.target, "open": True,
                       "hold_days": int(sn.iloc[-1] - sn.get(p.entry_date, 0))})
    return _SimResult(returns=pd.Series(rets, index=cal), weights=pd.DataFrame(W, index=cal, columns=syms),
                      trades=pd.DataFrame(trades), turnover=pd.Series(turnover, index=cal),
                      blocked_days=blocked)


def trade_stats(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return {"n_trades": 0, "hit_rate": float("nan"), "avg_win": float("nan"),
                "avg_loss": float("nan"), "payoff_ratio": float("nan"),
                "profit_factor": float("nan"), "avg_hold_days": float("nan"),
                "stop_exits": 0.0, "target_exits": 0.0, "signal_exits": 0.0}
    r = trades["return"]
    wins, losses = r[r > 0], -r[r < 0]
    reasons = trades.get("exit_reason", pd.Series(dtype=str)).fillna("")
    done = max(int((reasons != "open").sum()), 1)
    return {
        "n_trades": int(len(r)),
        "hit_rate": float((r > 0).mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "payoff_ratio": float(wins.mean() / losses.mean()) if len(wins) and len(losses) else float("nan"),
        "profit_factor": float(wins.sum() / losses.sum()) if losses.sum() > 0 else float("inf"),
        "avg_hold_days": float(trades["hold_days"].mean()) if "hold_days" in trades else float("nan"),
        "stop_exits": float(reasons.str.startswith("stop").sum() / done),
        "target_exits": float(reasons.str.startswith("target").sum() / done),
        "signal_exits": float((reasons == "signal").sum() / done),
    }


def _result(sim: _SimResult, bench: pd.Series, settings: Settings) -> BacktestResult:
    rets = sim.returns
    exposure = sim.weights.abs().sum(axis=1)
    metrics = performance_summary(rets, exposure, n_trials=settings.n_trials)
    metrics |= trade_stats(sim.trades)
    metrics |= alpha_beta(rets, bench)
    metrics["turnover_per_year"] = float(sim.turnover.mean() * 252)
    metrics["kill_switch_days"] = int(sim.blocked_days)
    return BacktestResult(returns=rets, equity=(1 + rets).cumprod(), weights=sim.weights,
                          trades=sim.trades, metrics=metrics, benchmark_returns=bench,
                          benchmark_equity=(1 + bench).cumprod(),
                          benchmark_metrics=performance_summary(bench))


def run_backtest(df: pd.DataFrame, prob: pd.Series, settings: Settings, symbol: str = "asset") -> BacktestResult:
    """Single-symbol sleeve: a full-size position uses the whole sleeve."""
    prob = prob.dropna()
    prob = prob[prob.index.isin(df.index)]
    if prob.empty:
        raise ValueError("no out-of-sample probabilities to backtest")
    sim = simulate({symbol: df}, {symbol: prob}, settings, alloc=1.0, gross_cap=settings.max_leverage)
    bench = df["close"].pct_change().reindex(sim.returns.index).fillna(0.0)
    bench.iloc[0] = 0.0
    return _result(sim, bench, settings)


def portfolio_backtest(prices: dict[str, pd.DataFrame], probs: dict[str, pd.Series],
                       settings: Settings) -> BacktestResult:
    """Multi-symbol portfolio with the live allocation rules: a full-size
    position is ``max_position_pct`` of equity, entries are filled best
    probability first until ``max_gross_exposure`` is reached."""
    probs = {k: v.dropna() for k, v in probs.items() if k in prices and v.dropna().size}
    if not probs:
        raise ValueError("nothing to backtest")
    sim = simulate(prices, probs, settings, alloc=settings.max_position_pct,
                   gross_cap=settings.max_gross_exposure)
    cc = pd.DataFrame({k: prices[k]["close"].pct_change() for k in probs}).reindex(sim.returns.index)
    bench = cc.mean(axis=1).fillna(0.0)
    bench.iloc[0] = 0.0
    return _result(sim, bench, settings)
