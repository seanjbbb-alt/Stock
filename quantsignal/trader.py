"""Turns analyses into orders and (optionally) sends them to the broker.

Rules, identical to the backtest:
- Open a long only if P(up) ≥ p_enter AND the skill gate passed AND no news
  veto AND not inside the earnings blackout.
- Size = sleeve size × max_position_pct of equity, scaled to fit
  max_gross_exposure. Entries are bracket orders (ATR stop + ATR target).
- Close a long when P(up) < p_exit or a severe-news veto fires.
- The daily-loss kill-switch blocks new entries (exits are still allowed).
"""
from __future__ import annotations

import csv
import math
import uuid
from dataclasses import dataclass, field

import pandas as pd

from .broker import Broker, LocalPaperBroker, OrderRequest, OrderResult
from .config import Settings
from .risk import RiskManager, bracket_prices
from .signals import SignalEngine, UniverseAnalysis


@dataclass
class PlannedOrder:
    symbol: str
    action: str  # BUY | SELL | HOLD | SKIP
    prob: float
    price: float
    qty: float = 0.0
    notional: float = 0.0
    target_weight: float = 0.0
    current_weight: float = 0.0
    stop_loss: float | None = None
    take_profit: float | None = None
    reasons: list[str] = field(default_factory=list)
    result: OrderResult | None = None

    def as_row(self) -> dict:
        return {"symbol": self.symbol, "action": self.action, "p_up": round(self.prob, 3),
                "price": round(self.price, 2), "qty": self.qty, "notional": round(self.notional, 2),
                "target_w": round(self.target_weight, 4), "current_w": round(self.current_weight, 4),
                "stop": self.stop_loss, "target": self.take_profit,
                "status": (self.result.status if self.result else ""),
                "reasons": " | ".join(self.reasons)}


@dataclass
class CycleReport:
    timestamp: pd.Timestamp
    dry_run: bool
    equity: float
    orders: list[PlannedOrder]
    account_ok: bool
    account_reasons: list[str]
    universe: UniverseAnalysis | None = None

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([o.as_row() for o in self.orders])


class Trader:
    def __init__(self, settings: Settings, broker: Broker, engine: SignalEngine | None = None):
        self.s = settings
        self.broker = broker
        self.engine = engine or SignalEngine(settings)
        self.risk = RiskManager(settings)

    # -------------------------------------------------------------- plan
    def plan(self, uni: UniverseAnalysis) -> tuple[list[PlannedOrder], object, list[str], bool]:
        s = self.s
        acct = self.broker.get_account()
        positions = self.broker.get_positions()
        chk = self.risk.account_check(acct.equity, acct.last_equity, acct.trading_blocked,
                                      prev_session_return=self.broker.last_session_return())
        equity = acct.equity
        orders: list[PlannedOrder] = []
        buys: list[PlannedOrder] = []
        held_gross = 0.0

        for sym, a in uni.analyses.items():
            pos = positions.get(sym)
            cur_w = (pos.market_value / equity) if (pos and equity > 0) else 0.0
            price = pos.current_price if (pos and pos.current_price) else a.last_close
            po = PlannedOrder(sym, "SKIP", a.prob_final, price, current_weight=cur_w)
            if pos and pos.qty > 0:
                if a.prob_final < s.p_exit or a.veto:
                    po.action, po.qty = "SELL", pos.qty
                    po.notional = pos.qty * price
                    po.reasons.append(a.veto or f"P(up) {a.prob_final:.3f} < exit {s.p_exit}")
                else:
                    po.action = "HOLD"
                    po.reasons.append("position open; bracket stop/target manage the exit")
                    held_gross += abs(cur_w)
            elif pos and pos.qty < 0:
                po.action = "HOLD"
                po.reasons.append("short position held outside this app's long-only rules")
                held_gross += abs(cur_w)
            else:
                if not chk.ok:
                    po.reasons += chk.reasons
                elif a.tradable and a.target_size > 0 and a.prob_final >= s.p_enter:
                    po.action = "BUY"
                    po.target_weight = a.target_size * s.max_position_pct
                    po.reasons.append(f"{a.recommendation}: P(up) {a.prob_final:.3f}, "
                                      f"OOS Sharpe {a.backtest.metrics['sharpe']:.2f}")
                    buys.append(po)
                else:
                    po.reasons += a.reasons or [f"{a.recommendation}: P(up) {a.prob_final:.3f} below entry {s.p_enter}"]
            orders.append(po)

        for sym, pos in positions.items():  # positions this run didn't analyse
            if sym not in uni.analyses:
                held_gross += abs(pos.market_value / equity) if equity > 0 else 0
                orders.append(PlannedOrder(sym, "HOLD", float("nan"), pos.current_price,
                                           current_weight=pos.market_value / equity if equity else 0,
                                           reasons=["not in scanned universe; left untouched"]))

        # Fill the remaining gross-exposure budget best probability first —
        # the same greedy rule the backtest simulates.
        room = max(0.0, s.max_gross_exposure - held_gross)
        buys.sort(key=lambda b: -b.prob)
        n_orders = sum(1 for o in orders if o.action == "SELL")
        cash_left = acct.buying_power
        for b in buys:
            a = uni.analyses[b.symbol]
            b.target_weight = min(b.target_weight, room)
            if b.target_weight <= 1e-6:
                b.action = "SKIP"
                b.reasons.append(f"gross exposure cap {s.max_gross_exposure:.0%} reached")
                continue
            if n_orders >= s.max_orders_per_cycle:
                b.action = "SKIP"
                b.reasons.append(f"max {s.max_orders_per_cycle} orders per cycle")
                continue
            notional = b.target_weight * equity
            qty = math.floor(notional / b.price) if b.price > 0 else 0
            if qty >= 1:
                b.qty, b.notional = float(qty), qty * b.price
                if s.use_bracket_orders:
                    b.stop_loss, b.take_profit = bracket_prices(b.price, a.atr, s)
            elif notional >= 1.0:
                b.notional = round(notional, 2)
                b.reasons.append("fractional notional order (no bracket — whole shares unaffordable)")
            rc = self.risk.order_check(b.symbol, b.notional, equity, cash_left, "buy")
            if not rc.ok:
                b.action = "SKIP"
                b.reasons += rc.reasons
                continue
            cash_left -= b.notional
            room -= b.target_weight
            n_orders += 1
        return orders, acct, chk.reasons, chk.ok

    # ----------------------------------------------------------- execute
    def execute(self, orders: list[PlannedOrder], dry_run: bool = True) -> list[PlannedOrder]:
        tag = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d")
        for o in orders:
            if o.action not in ("BUY", "SELL"):
                continue
            if dry_run:
                o.result = OrderResult(True, status="dry-run", message="not sent")
                continue
            if o.action == "SELL":
                o.result = self.broker.close_position(o.symbol)
            else:
                bracket = o.take_profit is not None and o.stop_loss is not None
                req = OrderRequest(symbol=o.symbol, side="buy",
                                   qty=o.qty if o.qty >= 1 else None,
                                   notional=None if o.qty >= 1 else o.notional,
                                   # Bracket legs inherit the parent's TIF: "day" would cancel
                                   # the protective stop at the close. Fractional orders must be "day".
                                   time_in_force="gtc" if bracket else "day",
                                   take_profit=o.take_profit, stop_loss=o.stop_loss,
                                   client_order_id=f"qs-{o.symbol}-{tag}-{uuid.uuid4().hex[:6]}")
                o.result = self.broker.submit_order(req)
        return orders

    def run_cycle(self, symbols: list[str], dry_run: bool = True, progress=None) -> CycleReport:
        uni = self.engine.run(symbols, progress=progress)
        from .ledger import record
        record(uni, self.s)
        if isinstance(self.broker, LocalPaperBroker):
            self.broker.enforce_brackets({s: a.prices for s, a in uni.analyses.items()})
        orders, acct, reasons, ok = self.plan(uni)
        self.execute(orders, dry_run=dry_run)
        report = CycleReport(pd.Timestamp.now(tz="UTC"), dry_run, acct.equity, orders, ok, reasons, uni)
        self.journal(report)
        return report

    def journal(self, report: CycleReport) -> None:
        path = self.s.ensure_cache_dir() / "journal.csv"
        new = not path.is_file()
        with path.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "dry_run", "broker", "symbol", "action", "p_up", "price", "qty",
                            "notional", "stop", "target", "status", "order_id", "message", "reasons"])
            for o in report.orders:
                r = o.result
                w.writerow([report.timestamp.isoformat(), report.dry_run, self.broker.name, o.symbol,
                            o.action, f"{o.prob:.4f}", f"{o.price:.4f}", o.qty, f"{o.notional:.2f}",
                            o.stop_loss, o.take_profit, r.status if r else "", r.order_id if r else "",
                            r.message if r else "", " | ".join(o.reasons)])
