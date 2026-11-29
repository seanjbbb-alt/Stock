"""Position sizing and pre-trade risk controls, shared by the backtest and
the live trader so that what you test is what you trade.

Sizing = conviction × volatility targeting, capped by fractional Kelly.
- Volatility targeting (Moreira & Muir 2017; Barroso & Santa-Clara 2015):
  scale exposure inversely to recent volatility.
- Kelly (1956) / Thorp: the growth-optimal fraction for a bet that wins W
  with probability p and loses L otherwise is f* = (pW − (1−p)L) / (WL).
  Full Kelly is far too aggressive when p is estimated with error, so we use
  a fraction (default ¼).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import Settings


def kelly_fraction(p: float, avg_win: float, avg_loss: float) -> float:
    """Growth-optimal fraction of capital for a binary-outcome trade."""
    if avg_win <= 0 or avg_loss <= 0 or not (0 < p < 1):
        return 0.0
    return (p * avg_win - (1 - p) * avg_loss) / (avg_win * avg_loss)


def position_size(p_up: float, ann_vol: float, settings: Settings, side: int = 1,
                  avg_win: float | None = None, avg_loss: float | None = None) -> float:
    """Fraction of the sleeve's capital to deploy (0..max_leverage)."""
    if p_up is None or not math.isfinite(p_up):
        return 0.0
    q = p_up if side > 0 else 1 - p_up
    span = max(settings.p_full - 0.5, 1e-6)
    conviction = min(max((q - 0.5) / span, 0.0), 1.0)
    if not ann_vol or not math.isfinite(ann_vol) or ann_vol <= 0:
        return 0.0
    vol_scale = min(settings.max_leverage, settings.vol_target / ann_vol)
    size = conviction * vol_scale
    if avg_win and avg_loss:
        size = min(size, max(0.0, settings.kelly_fraction * kelly_fraction(q, avg_win, avg_loss)))
    return float(min(size, settings.max_leverage))


def bracket_prices(entry: float, atr: float, settings: Settings, side: int = 1) -> tuple[float, float]:
    """(stop_loss, take_profit) at ATR multiples, rounded to valid ticks."""
    tick = 0.01 if entry >= 1 else 0.0001
    digits = 2 if entry >= 1 else 4
    stop = entry - side * settings.stop_atr_mult * atr
    take = entry + side * settings.take_profit_atr_mult * atr
    stop = max(stop, tick) if side > 0 else stop
    return round(stop, digits), round(take, digits)


@dataclass
class RiskCheck:
    ok: bool
    reasons: list[str] = field(default_factory=list)

    def fail(self, reason: str) -> "RiskCheck":
        self.ok = False
        self.reasons.append(reason)
        return self


class RiskManager:
    def __init__(self, settings: Settings):
        self.s = settings

    def account_check(self, equity: float, last_equity: float | None,
                      trading_blocked: bool = False,
                      prev_session_return: float | None = None) -> RiskCheck:
        """Kill-switch. ``last_equity`` is equity at the previous close, so
        ``equity/last_equity`` is today's P&L (meaningful intraday). A
        pre-market run sees ~0 there, so the last *completed* session's
        return is checked too — the same rule the backtest applies."""
        chk = RiskCheck(True)
        limit = self.s.daily_loss_limit_pct
        if trading_blocked:
            chk.fail("broker reports trading is blocked on this account")
        if equity <= 0:
            chk.fail("account equity is zero")
        if last_equity and last_equity > 0:
            day_pnl = equity / last_equity - 1
            if day_pnl <= -limit:
                chk.fail(f"daily loss limit hit today ({day_pnl:.2%} ≤ −{limit:.0%}); no new entries")
        if prev_session_return is not None and prev_session_return <= -limit:
            chk.fail(f"previous session lost {prev_session_return:.2%} (≤ −{limit:.0%}); "
                     "no new entries this session")
        return chk

    def scale_to_gross(self, targets: dict[str, float]) -> dict[str, float]:
        gross = sum(abs(w) for w in targets.values())
        if gross <= self.s.max_gross_exposure or gross == 0:
            return dict(targets)
        k = self.s.max_gross_exposure / gross
        return {sym: w * k for sym, w in targets.items()}

    def order_check(self, symbol: str, notional: float, equity: float, buying_power: float,
                    side: str, current_value: float = 0.0) -> RiskCheck:
        chk = RiskCheck(True)
        if notional <= 0:
            return chk.fail("order size rounds to zero")
        if side == "buy":
            if current_value + notional > self.s.max_position_pct * equity * 1.02:
                chk.fail(f"{symbol}: position would exceed {self.s.max_position_pct:.0%} of equity")
            if notional > buying_power:
                chk.fail(f"{symbol}: insufficient buying power (${buying_power:,.0f})")
        return chk
