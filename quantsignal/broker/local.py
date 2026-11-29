"""Offline paper broker. State is a JSON file, fills happen at the latest
price plus slippage, and bracket legs (stop / take-profit) are enforced
against each new daily bar on the next cycle."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Callable

import pandas as pd

from .base import Account, Broker, BrokerError, OrderRequest, OrderResult, Position

PriceFn = Callable[[str], float]


class LocalPaperBroker(Broker):
    name = "local-paper"
    paper = True

    def __init__(self, state_path: str | Path, price_fn: PriceFn, starting_cash: float = 100_000.0,
                 slippage_bps: float = 5.0, commission_bps: float = 1.0):
        self.path = Path(state_path).expanduser()
        self.price_fn = price_fn
        self.slip = slippage_bps / 1e4
        self.comm = commission_bps / 1e4
        if self.path.is_file():
            self.state = json.loads(self.path.read_text())
        else:
            self.state = {"cash": starting_cash, "positions": {}, "orders": [],
                          "last_equity": starting_cash, "equity_date": None, "history": []}
            self._save()

    # ----------------------------------------------------------- internals
    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, default=str))
        tmp.replace(self.path)

    def _price(self, symbol: str) -> float:
        px = float(self.price_fn(symbol))
        if not px or px <= 0:
            raise BrokerError(f"no price for {symbol}")
        return px

    def _mark(self) -> float:
        value = 0.0
        for sym, p in self.state["positions"].items():
            try:
                value += p["qty"] * self._price(sym)
            except BrokerError:
                value += p["qty"] * p["avg_price"]
        return self.state["cash"] + value

    def _roll_day(self) -> None:
        today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
        if self.state.get("equity_date") != today:
            eq = self._mark()
            self.state["last_equity"] = eq
            self.state["equity_date"] = today
            self.state["history"].append({"date": today, "equity": eq})
            self._save()

    # ------------------------------------------------------------- Broker
    def get_account(self) -> Account:
        self._roll_day()
        eq = self._mark()
        return Account(equity=eq, cash=self.state["cash"], buying_power=max(self.state["cash"], 0.0),
                       last_equity=self.state.get("last_equity"), paper=True)

    def get_positions(self) -> dict[str, Position]:
        out = {}
        for sym, p in self.state["positions"].items():
            try:
                px = self._price(sym)
            except BrokerError:
                px = p["avg_price"]
            out[sym] = Position(sym, p["qty"], p["avg_price"], p["qty"] * px, px)
        return out

    def submit_order(self, order: OrderRequest) -> OrderResult:
        px = self._price(order.symbol)
        side = order.side.lower()
        fill = px * (1 + self.slip) if side == "buy" else px * (1 - self.slip)
        if order.order_type == "limit" and order.limit_price is not None:
            if (side == "buy" and fill > order.limit_price) or (side == "sell" and fill < order.limit_price):
                return OrderResult(False, status="rejected", message="limit not marketable (local broker fills immediately or not at all)")
        qty = order.qty if order.qty is not None else (order.notional or 0) / fill
        if qty <= 0:
            return OrderResult(False, status="rejected", message="zero quantity")
        pos = self.state["positions"].get(order.symbol)
        cost = qty * fill
        fee = cost * self.comm
        if side == "buy":
            if cost + fee > self.state["cash"] + 1e-6:
                return OrderResult(False, status="rejected", message="insufficient cash")
            self.state["cash"] -= cost + fee
            if pos:
                total = pos["qty"] + qty
                pos["avg_price"] = (pos["avg_price"] * pos["qty"] + fill * qty) / total
                pos["qty"] = total
            else:
                pos = {"qty": qty, "avg_price": fill}
                self.state["positions"][order.symbol] = pos
            if order.is_bracket:
                pos["stop_loss"], pos["take_profit"] = order.stop_loss, order.take_profit
        else:
            held = pos["qty"] if pos else 0.0
            if qty > held + 1e-9:
                return OrderResult(False, status="rejected", message="local broker does not support short selling")
            self.state["cash"] += cost - fee
            pos["qty"] = held - qty
            if pos["qty"] <= 1e-9:
                del self.state["positions"][order.symbol]
        oid = order.client_order_id or uuid.uuid4().hex[:12]
        self.state["orders"].append({"id": oid, "time": pd.Timestamp.now(tz="UTC").isoformat(),
                                     "symbol": order.symbol, "side": side, "qty": qty,
                                     "price": fill, "stop_loss": order.stop_loss,
                                     "take_profit": order.take_profit})
        self._save()
        return OrderResult(True, order_id=oid, status="filled", filled_qty=qty, filled_price=fill)

    def close_position(self, symbol: str) -> OrderResult:
        pos = self.state["positions"].get(symbol)
        if not pos:
            return OrderResult(False, status="rejected", message=f"no position in {symbol}")
        return self.submit_order(OrderRequest(symbol=symbol, side="sell", qty=pos["qty"]))

    def enforce_brackets(self, bars: dict[str, pd.DataFrame]) -> list[OrderResult]:
        """Exit positions whose stop or target was crossed by the latest bar.
        If both were inside the bar's range, assume the stop hit first."""
        results = []
        for sym, pos in list(self.state["positions"].items()):
            bar = bars.get(sym)
            if bar is None or bar.empty or pos.get("stop_loss") is None:
                continue
            last = bar.iloc[-1]
            hit = None
            if last["low"] <= pos["stop_loss"]:
                hit = ("stop", pos["stop_loss"])
            elif last["high"] >= pos["take_profit"]:
                hit = ("target", pos["take_profit"])
            if hit:
                kind, level = hit
                qty = pos["qty"]
                fill = level * (1 - self.slip)
                self.state["cash"] += qty * fill * (1 - self.comm)
                del self.state["positions"][sym]
                self.state["orders"].append({"id": uuid.uuid4().hex[:12], "time": pd.Timestamp.now(tz="UTC").isoformat(),
                                             "symbol": sym, "side": "sell", "qty": qty, "price": fill,
                                             "reason": kind})
                results.append(OrderResult(True, status=f"{kind}-filled", filled_qty=qty, filled_price=fill,
                                           message=f"{sym} {kind} at {level:.2f}"))
        if results:
            self._save()
        return results

    def list_orders(self, status: str = "all") -> list[dict]:
        return list(self.state["orders"])

    def equity_history(self, days: int = 30) -> pd.Series:
        hist = self.state.get("history") or []
        if not hist:
            return pd.Series(dtype=float)
        s = pd.Series({pd.Timestamp(h["date"]): float(h["equity"]) for h in hist}).sort_index()
        return s.iloc[-days:]

    def last_session_return(self, now: pd.Timestamp | None = None) -> float | None:
        # Snapshots are taken at the first call of each day, i.e. they already
        # reflect the latest completed close, so no "today" entry is dropped.
        hist = self.equity_history(15)
        return float(hist.iloc[-1] / hist.iloc[-2] - 1) if len(hist) >= 2 else None
