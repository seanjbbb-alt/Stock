"""Alpaca Trading API v2 client (paper and live) using plain REST calls.

Docs: https://docs.alpaca.markets/reference — orders support bracket
orders (entry + take-profit limit + stop-loss stop) which this app uses so
every position has a protective stop at the broker, even if the app is off.
Paper and live share the same API; only the base URL and keys differ.
"""
from __future__ import annotations

import pandas as pd
import requests

from .base import Account, Broker, BrokerError, OrderRequest, OrderResult, Position

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"


def _fmt_price(px: float) -> str:
    return f"{px:.2f}" if px >= 1 else f"{px:.4f}"


def _fmt_qty(q: float) -> str:
    return str(int(q)) if float(q).is_integer() else f"{q:.6f}".rstrip("0").rstrip(".")


class AlpacaBroker(Broker):
    name = "alpaca"

    def __init__(self, key_id: str, secret_key: str, paper: bool = True,
                 session: requests.Session | None = None, data_feed: str = "iex"):
        if not key_id or not secret_key:
            raise BrokerError("Alpaca API keys are missing (set APCA_API_KEY_ID / APCA_API_SECRET_KEY)")
        self.paper = paper
        self.base = PAPER_URL if paper else LIVE_URL
        self.session = session or requests.Session()
        self.session.headers.update({"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret_key,
                                     "Content-Type": "application/json"})
        self.data_feed = data_feed

    def _req(self, method: str, path: str, base: str | None = None, **kw):
        url = f"{base or self.base}{path}"
        try:
            resp = self.session.request(method, url, timeout=30, **kw)
        except requests.RequestException as exc:
            raise BrokerError(f"Alpaca {method} {path} failed: {exc}") from exc
        if resp.status_code >= 400:
            try:
                msg = resp.json().get("message", resp.text)
            except ValueError:
                msg = resp.text
            raise BrokerError(f"Alpaca {method} {path}: HTTP {resp.status_code} – {msg}")
        if resp.status_code == 204 or not resp.content:
            return {}
        return resp.json()

    # ------------------------------------------------------------- Broker
    def get_account(self) -> Account:
        a = self._req("GET", "/v2/account")
        return Account(equity=float(a.get("equity", 0)), cash=float(a.get("cash", 0)),
                       buying_power=float(a.get("buying_power", 0)),
                       last_equity=float(a["last_equity"]) if a.get("last_equity") else None,
                       trading_blocked=bool(a.get("trading_blocked") or a.get("account_blocked")),
                       currency=a.get("currency", "USD"), paper=self.paper)

    def get_positions(self) -> dict[str, Position]:
        out = {}
        for p in self._req("GET", "/v2/positions"):
            out[p["symbol"]] = Position(symbol=p["symbol"], qty=float(p["qty"]),
                                        avg_price=float(p["avg_entry_price"]),
                                        market_value=float(p["market_value"]),
                                        current_price=float(p.get("current_price") or 0))
        return out

    def build_payload(self, o: OrderRequest) -> dict:
        payload: dict = {"symbol": o.symbol.upper(), "side": o.side.lower(), "type": o.order_type,
                         "time_in_force": o.time_in_force}
        if o.qty is not None:
            payload["qty"] = _fmt_qty(o.qty)
        elif o.notional is not None:
            payload["notional"] = f"{o.notional:.2f}"
        else:
            raise BrokerError("order needs qty or notional")
        if o.order_type == "limit":
            if o.limit_price is None:
                raise BrokerError("limit order needs limit_price")
            payload["limit_price"] = _fmt_price(o.limit_price)
        if o.is_bracket:
            if o.qty is None or not float(o.qty).is_integer():
                raise BrokerError("bracket orders require a whole-share qty")
            if o.time_in_force not in ("day", "gtc"):
                raise BrokerError("bracket orders require time_in_force day or gtc")
            payload["order_class"] = "bracket"
            payload["take_profit"] = {"limit_price": _fmt_price(o.take_profit)}
            payload["stop_loss"] = {"stop_price": _fmt_price(o.stop_loss)}
        if o.client_order_id:
            payload["client_order_id"] = o.client_order_id[:48]
        return payload

    def submit_order(self, order: OrderRequest) -> OrderResult:
        payload = self.build_payload(order)
        try:
            r = self._req("POST", "/v2/orders", json=payload)
        except BrokerError as exc:
            return OrderResult(False, status="rejected", message=str(exc), raw={"request": payload})
        return OrderResult(True, order_id=r.get("id", ""), status=r.get("status", ""),
                           filled_qty=float(r.get("filled_qty") or 0),
                           filled_price=float(r["filled_avg_price"]) if r.get("filled_avg_price") else None,
                           raw=r)

    def close_position(self, symbol: str) -> OrderResult:
        # Cancel the bracket legs first, otherwise the shares are "held" by them.
        self.cancel_open_orders(symbol)
        try:
            r = self._req("DELETE", f"/v2/positions/{symbol.upper()}")
        except BrokerError as exc:
            return OrderResult(False, status="rejected", message=str(exc))
        return OrderResult(True, order_id=r.get("id", ""), status=r.get("status", "accepted"), raw=r)

    def is_market_open(self) -> bool | None:
        try:
            return bool(self._req("GET", "/v2/clock").get("is_open"))
        except BrokerError:
            return None

    def clock(self) -> dict:
        return self._req("GET", "/v2/clock")

    def list_orders(self, status: str = "open") -> list[dict]:
        return self._req("GET", "/v2/orders", params={"status": status, "limit": 200, "nested": "true"})

    def cancel_open_orders(self, symbol: str | None = None) -> int:
        n = 0
        for o in self.list_orders("open"):
            if symbol and o.get("symbol") != symbol.upper():
                continue
            try:
                self._req("DELETE", f"/v2/orders/{o['id']}")
                n += 1
            except BrokerError:
                pass
        return n

    def equity_history(self, days: int = 30) -> pd.Series:
        try:
            r = self._req("GET", "/v2/account/portfolio/history",
                          params={"period": "1M", "timeframe": "1D", "intraday_reporting": "market_hours"})
        except BrokerError:
            return pd.Series(dtype=float)
        ts, eq = r.get("timestamp") or [], r.get("equity") or []
        if not ts:
            return pd.Series(dtype=float)
        idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
        s = pd.Series([float(x) if x is not None else float("nan") for x in eq], index=idx)
        return s[~s.index.duplicated(keep="last")].iloc[-days:]

    def latest_price(self, symbol: str) -> float:
        r = self._req("GET", f"/v2/stocks/{symbol.upper()}/trades/latest", base=DATA_URL,
                      params={"feed": self.data_feed})
        return float(r["trade"]["p"])
