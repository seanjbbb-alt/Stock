import json

import pandas as pd
import pytest

from quantsignal.broker import AlpacaBroker, BrokerError, LocalPaperBroker, OrderRequest, make_broker
from quantsignal.config import LIVE_TRADING_PASSPHRASE, Settings
from quantsignal.data.prices import drop_incomplete_bar, normalize_ohlcv
from quantsignal.signals import SymbolAnalysis, UniverseAnalysis
from quantsignal.trader import Trader


# ------------------------------------------------------------- local broker
def test_local_broker_round_trip(tmp_path):
    px = {"AAA": 100.0}
    b = LocalPaperBroker(tmp_path / "acct.json", lambda s: px[s], starting_cash=10_000,
                         slippage_bps=0, commission_bps=0)
    r = b.submit_order(OrderRequest("AAA", "buy", qty=10, stop_loss=95, take_profit=110))
    assert r.ok and b.get_account().cash == pytest.approx(9_000)
    px["AAA"] = 105.0
    assert b.get_account().equity == pytest.approx(10_050)
    assert not b.submit_order(OrderRequest("AAA", "buy", qty=1000)).ok  # insufficient cash
    assert b.close_position("AAA").ok
    assert b.get_positions() == {} and b.get_account().cash == pytest.approx(10_050)
    # state persists
    assert LocalPaperBroker(tmp_path / "acct.json", lambda s: px[s]).get_account().cash == pytest.approx(10_050)


def test_local_broker_enforces_stop(tmp_path):
    b = LocalPaperBroker(tmp_path / "a.json", lambda s: 100.0, 10_000, 0, 0)
    b.submit_order(OrderRequest("AAA", "buy", qty=10, stop_loss=95, take_profit=110))
    bar = pd.DataFrame({"open": [99], "high": [111], "low": [94], "close": [100]},
                       index=[pd.Timestamp("2024-01-02")])
    res = b.enforce_brackets({"AAA": bar})
    assert res and res[0].status == "stop-filled"  # both touched → assume stop first
    assert b.get_account().cash == pytest.approx(9_950)


# ------------------------------------------------------------ alpaca client
class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._p = status, payload
        self.content = json.dumps(payload).encode()
        self.text = json.dumps(payload)

    def json(self):
        return self._p


class FakeSession:
    def __init__(self, responses):
        self.headers, self.calls, self.responses = {}, [], responses

    def request(self, method, url, timeout=None, **kw):
        self.calls.append((method, url, kw))
        return self.responses.get((method, url.split(".markets")[1].split("?")[0]), FakeResponse(200, {}))


def test_alpaca_bracket_payload_and_paper_url():
    sess = FakeSession({("POST", "/v2/orders"): FakeResponse(200, {"id": "o1", "status": "accepted"})})
    b = AlpacaBroker("k", "s", paper=True, session=sess)
    r = b.submit_order(OrderRequest("aapl", "buy", qty=3.0, take_profit=210.456, stop_loss=180.1,
                                    client_order_id="qs-1"))
    method, url, kw = sess.calls[0]
    assert url.startswith("https://paper-api.alpaca.markets/v2/orders")
    assert kw["json"] == {"symbol": "AAPL", "side": "buy", "type": "market", "time_in_force": "day",
                          "qty": "3", "order_class": "bracket", "take_profit": {"limit_price": "210.46"},
                          "stop_loss": {"stop_price": "180.10"}, "client_order_id": "qs-1"}
    assert r.ok and r.order_id == "o1"


def test_alpaca_rejects_fractional_bracket_and_reports_errors():
    b = AlpacaBroker("k", "s", session=FakeSession({}))
    with pytest.raises(BrokerError):
        b.build_payload(OrderRequest("X", "buy", qty=1.5, take_profit=2, stop_loss=1))
    sess = FakeSession({("GET", "/v2/account"): FakeResponse(403, {"message": "forbidden"})})
    with pytest.raises(BrokerError, match="403"):
        AlpacaBroker("k", "s", session=sess).get_account()


def test_alpaca_account_parsing():
    sess = FakeSession({("GET", "/v2/account"): FakeResponse(200, {
        "equity": "10500", "cash": "2000", "buying_power": "4000", "last_equity": "10000",
        "trading_blocked": False})})
    a = AlpacaBroker("k", "s", session=sess).get_account()
    assert a.equity == 10500 and a.last_equity == 10000 and not a.trading_blocked


def test_live_trading_is_locked_by_default(tmp_path):
    s = Settings(broker="alpaca", alpaca_key_id="k", alpaca_secret_key="s", cache_dir=tmp_path)
    with pytest.raises(BrokerError, match="locked"):
        make_broker(s, live=True)
    assert make_broker(s).paper is True
    unlocked = Settings(broker="alpaca", alpaca_key_id="k", alpaca_secret_key="s",
                        enable_live_trading=LIVE_TRADING_PASSPHRASE)
    assert make_broker(unlocked, live=True).paper is False
    with pytest.raises(BrokerError):
        make_broker(Settings(cache_dir=tmp_path, broker="local"), live=True, price_fn=lambda s: 1.0)


# ------------------------------------------------------------------ trader
def _analysis(sym, prob, tradable=True, size=1.0, veto=None, close=100.0):
    class BT:
        metrics = {"sharpe": 1.0}
        trades = pd.DataFrame(columns=["return"])
    return SymbolAnalysis(
        symbol=sym, last_date=pd.Timestamp("2024-06-03"), last_close=close, prob_model=prob,
        prob_final=prob, news_score=0.0, news=[], veto=veto, drivers=[], fib={}, atr=2.0, ann_vol=0.2,
        oos={}, backtest=BT(), skill_ok=tradable, skill_reasons=[], tradable=tradable,
        recommendation="BUY", reasons=[], target_size=size, days_to_earnings=None)


def _universe(*analyses):
    return UniverseAnalysis({a.symbol: a for a in analyses}, None, None, {}, "overlay", 0)


def test_trader_plans_buys_sells_and_skips(tmp_path):
    s = Settings(cache_dir=tmp_path, max_position_pct=0.1, max_gross_exposure=0.9,
                 slippage_bps=0, cost_bps=0)
    px = {"BUYME": 100.0, "HELD": 50.0, "WEAK": 20.0, "NOEDGE": 10.0}
    broker = LocalPaperBroker(tmp_path / "a.json", lambda x: px[x], 100_000, 0, 0)
    broker.submit_order(OrderRequest("HELD", "buy", qty=100))
    uni = _universe(_analysis("BUYME", 0.62), _analysis("HELD", 0.45, close=50),
                    _analysis("WEAK", 0.52, close=20), _analysis("NOEDGE", 0.70, tradable=False, size=0, close=10))
    t = Trader(s, broker)
    orders, acct, reasons, ok = t.plan(uni)
    by = {o.symbol: o for o in orders}
    assert by["BUYME"].action == "BUY" and by["BUYME"].qty == 100  # 10% of ~$100k at $100
    assert by["BUYME"].stop_loss == 96.0 and by["BUYME"].take_profit == 106.0
    assert by["HELD"].action == "SELL"
    assert by["WEAK"].action == "SKIP" and by["NOEDGE"].action == "SKIP"
    t.execute(orders, dry_run=False)
    pos = broker.get_positions()
    assert "BUYME" in pos and "HELD" not in pos


def test_kill_switch_blocks_entries_but_allows_exits(tmp_path):
    s = Settings(cache_dir=tmp_path, daily_loss_limit_pct=0.03)
    px = {"A": 100.0, "B": 100.0}
    broker = LocalPaperBroker(tmp_path / "a.json", lambda x: px[x], 100_000, 0, 0)
    broker.submit_order(OrderRequest("B", "buy", qty=500))
    broker.get_account()  # stamps today's starting equity
    px["B"] = 90.0  # −$5,000 → −5% on the day
    orders, acct, reasons, ok = Trader(s, broker).plan(_universe(_analysis("A", 0.7), _analysis("B", 0.4)))
    by = {o.symbol: o for o in orders}
    assert not ok and by["A"].action == "SKIP" and by["B"].action == "SELL"


def test_dry_run_sends_nothing(tmp_path):
    s = Settings(cache_dir=tmp_path)
    broker = LocalPaperBroker(tmp_path / "a.json", lambda x: 100.0, 100_000, 0, 0)
    t = Trader(s, broker)
    orders, *_ = t.plan(_universe(_analysis("A", 0.7)))
    t.execute(orders, dry_run=True)
    assert broker.get_positions() == {} and orders[0].result.status == "dry-run"


# ------------------------------------------------------------- price utils
def test_normalize_yfinance_multiindex():
    cols = pd.MultiIndex.from_product([["Close", "High", "Low", "Open", "Volume"], ["AAPL"]],
                                      names=["Price", "Ticker"])
    df = pd.DataFrame([[10, 11, 9, 9.5, 100], [10.5, 11, 10, 10, 120]], columns=cols,
                      index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"], tz="America/New_York"))
    out = normalize_ohlcv(df)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.tz is None and out["close"].iloc[-1] == 10.5


def test_drop_incomplete_bar():
    df = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2024-06-03", "2024-06-04"]))
    during = pd.Timestamp("2024-06-04 11:00", tz="America/New_York")
    after = pd.Timestamp("2024-06-04 17:00", tz="America/New_York")
    assert len(drop_incomplete_bar(df, during)) == 1
    assert len(drop_incomplete_bar(df, after)) == 2


def test_trader_sends_gtc_brackets_to_alpaca(tmp_path):
    sess = FakeSession({
        ("GET", "/v2/account"): FakeResponse(200, {"equity": "100000", "cash": "100000",
                                                   "buying_power": "100000", "last_equity": "100000"}),
        ("GET", "/v2/positions"): FakeResponse(200, []),
        ("GET", "/v2/account/portfolio/history"): FakeResponse(200, {"timestamp": [], "equity": []}),
        ("POST", "/v2/orders"): FakeResponse(200, {"id": "o1", "status": "accepted"}),
    })
    broker = AlpacaBroker("k", "s", session=sess)
    t = Trader(Settings(cache_dir=tmp_path), broker)
    orders, *_ = t.plan(_universe(_analysis("AAA", 0.7)))
    t.execute(orders, dry_run=False)
    posted = [kw["json"] for m, u, kw in sess.calls if m == "POST"]
    assert posted and posted[0]["order_class"] == "bracket"
    assert posted[0]["time_in_force"] == "gtc"  # 'day' would cancel the stop at the close


def test_trader_allocates_gross_budget_best_probability_first(tmp_path):
    s = Settings(cache_dir=tmp_path, max_position_pct=0.5, max_gross_exposure=0.6)
    broker = LocalPaperBroker(tmp_path / "a.json", lambda x: 10.0, 100_000, 0, 0)
    orders, *_ = Trader(s, broker).plan(_universe(_analysis("LOW", 0.60, close=10.0),
                                                  _analysis("HIGH", 0.70, close=10.0),
                                                  _analysis("MID", 0.65, close=10.0)))
    by = {o.symbol: o for o in orders}
    assert by["HIGH"].target_weight == pytest.approx(0.5)
    assert by["MID"].target_weight == pytest.approx(0.1)
    assert by["LOW"].action == "SKIP" and "gross exposure cap" in " ".join(by["LOW"].reasons)


def test_previous_session_loss_blocks_premarket_entries(tmp_path):
    broker = LocalPaperBroker(tmp_path / "a.json", lambda x: 10.0, 100_000, 0, 0)
    broker.state["history"] = [{"date": "2024-06-03", "equity": 100_000.0},
                               {"date": "2024-06-04", "equity": 95_000.0}]
    broker.state["equity_date"] = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    assert broker.last_session_return() == pytest.approx(-0.05)
    orders, acct, reasons, ok = Trader(Settings(cache_dir=tmp_path), broker).plan(_universe(_analysis("A", 0.7)))
    assert not ok and orders[0].action == "SKIP" and "previous session" in " ".join(reasons)


def test_alpaca_equity_history_and_session_return():
    ts = [int(pd.Timestamp(d, tz="America/New_York").timestamp()) for d in
          ("2024-06-03 16:00", "2024-06-04 16:00", "2024-06-05 16:00")]
    sess = FakeSession({("GET", "/v2/account/portfolio/history"):
                        FakeResponse(200, {"timestamp": ts, "equity": [100.0, 102.0, None]})})
    b = AlpacaBroker("k", "s", session=sess)
    hist = b.equity_history()
    assert list(hist.index.strftime("%Y-%m-%d")) == ["2024-06-03", "2024-06-04", "2024-06-05"]
    now = pd.Timestamp("2024-06-05 09:00", tz="America/New_York")
    assert b.last_session_return(now) == pytest.approx(0.02)
