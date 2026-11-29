from __future__ import annotations

from ..config import Settings
from .alpaca import AlpacaBroker
from .base import Account, Broker, BrokerError, OrderRequest, OrderResult, Position
from .local import LocalPaperBroker


def make_broker(settings: Settings, live: bool = False, price_fn=None) -> Broker:
    """Create the configured broker. Live trading needs BOTH the ``live``
    argument and ``QS_ENABLE_LIVE_TRADING=I_ACCEPT_THE_RISK`` in the env."""
    if settings.broker == "alpaca":
        paper = True
        if live:
            if not settings.live_trading_unlocked:
                raise BrokerError("live trading is locked: set QS_ENABLE_LIVE_TRADING=I_ACCEPT_THE_RISK "
                                  "and use live API keys")
            paper = False
        elif not settings.alpaca_paper:
            raise BrokerError("APCA_API_BASE_URL points at the live endpoint; pass --live explicitly")
        return AlpacaBroker(settings.alpaca_key_id, settings.alpaca_secret_key, paper=paper,
                            data_feed=settings.alpaca_data_feed)
    if live:
        raise BrokerError("the local broker is paper-only; use --broker alpaca for live trading")
    if price_fn is None:
        raise BrokerError("local broker needs a price function")
    return LocalPaperBroker(settings.ensure_cache_dir() / "paper_account.json", price_fn,
                            starting_cash=settings.local_starting_cash,
                            slippage_bps=settings.slippage_bps, commission_bps=settings.cost_bps)


__all__ = ["Account", "AlpacaBroker", "Broker", "BrokerError", "LocalPaperBroker", "OrderRequest",
           "OrderResult", "Position", "make_broker"]
