from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


class BrokerError(RuntimeError):
    pass


@dataclass
class Account:
    equity: float
    cash: float
    buying_power: float
    last_equity: float | None = None  # equity at previous close (for the kill-switch)
    trading_blocked: bool = False
    currency: str = "USD"
    paper: bool = True


@dataclass
class Position:
    symbol: str
    qty: float
    avg_price: float
    market_value: float
    current_price: float

    @property
    def unrealized_pct(self) -> float:
        return self.current_price / self.avg_price - 1 if self.avg_price else 0.0


@dataclass
class OrderRequest:
    symbol: str
    side: str  # buy | sell
    qty: float | None = None
    notional: float | None = None
    order_type: str = "market"  # market | limit
    time_in_force: str = "day"
    limit_price: float | None = None
    take_profit: float | None = None  # bracket legs
    stop_loss: float | None = None
    client_order_id: str | None = None

    @property
    def is_bracket(self) -> bool:
        return self.take_profit is not None and self.stop_loss is not None


@dataclass
class OrderResult:
    ok: bool
    order_id: str = ""
    status: str = ""
    message: str = ""
    filled_qty: float = 0.0
    filled_price: float | None = None
    raw: dict = field(default_factory=dict)


class Broker(ABC):
    name = "broker"
    paper = True

    @abstractmethod
    def get_account(self) -> Account: ...

    @abstractmethod
    def get_positions(self) -> dict[str, Position]: ...

    @abstractmethod
    def submit_order(self, order: OrderRequest) -> OrderResult: ...

    @abstractmethod
    def close_position(self, symbol: str) -> OrderResult: ...

    def is_market_open(self) -> bool | None:
        return None

    def equity_history(self, days: int = 30) -> pd.Series:
        """Daily closing equity (index = session date). Empty if unknown."""
        return pd.Series(dtype=float)

    def last_session_return(self, now: pd.Timestamp | None = None) -> float | None:
        """Return of the last *completed* session, ignoring today's entry
        until the 16:00 New York close."""
        hist = self.equity_history(15).dropna()
        hist = hist[hist > 0]
        now = now or pd.Timestamp.now(tz="America/New_York")
        if len(hist) and pd.Timestamp(hist.index[-1]).date() == now.date() and (now.hour, now.minute) < (16, 0):
            hist = hist.iloc[:-1]
        if len(hist) < 2:
            return None
        return float(hist.iloc[-1] / hist.iloc[-2] - 1)

    def cancel_open_orders(self, symbol: str | None = None) -> int:
        return 0

    def list_orders(self, status: str = "open") -> list[dict]:
        return []
