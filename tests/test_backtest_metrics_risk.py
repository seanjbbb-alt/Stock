import numpy as np
import pandas as pd
import pytest

from quantsignal.backtest import portfolio_backtest, run_backtest
from quantsignal.config import Settings
from quantsignal.metrics import alpha_beta, deflated_sharpe, max_drawdown, probabilistic_sharpe, sharpe
from quantsignal.risk import RiskManager, bracket_prices, kelly_fraction, position_size


def test_always_long_matches_buy_and_hold_before_costs(prices):
    s = Settings(cost_bps=0, slippage_bps=0, vol_target=10.0, max_leverage=1.0, use_bracket_orders=False)
    prob = pd.Series(0.99, index=prices.index[300:])
    bt = run_backtest(prices, prob, s)
    # From the third day on, the sleeve is fully invested exactly like buy & hold.
    np.testing.assert_allclose(bt.returns.iloc[3:], bt.benchmark_returns.iloc[3:], atol=1e-12)


def test_costs_reduce_returns(prices):
    rng = np.random.default_rng(3)
    prob = pd.Series(rng.uniform(0.3, 0.8, len(prices) - 300), index=prices.index[300:])
    free = run_backtest(prices, prob, Settings(cost_bps=0, slippage_bps=0))
    paid = run_backtest(prices, prob, Settings(cost_bps=5, slippage_bps=10))
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]
    assert paid.metrics["n_trades"] == free.metrics["n_trades"] > 10


def test_signal_cannot_trade_on_same_bar(prices):
    """A perfect *same-day* signal must not be exploitable with next-open fills."""
    s = Settings(cost_bps=0, slippage_bps=0, vol_target=10.0)
    same_day_up = (prices["close"] > prices["open"]).astype(float) * 0.98 + 0.01
    prob = same_day_up.iloc[300:]
    bt = run_backtest(prices, prob, s)
    assert bt.metrics["sharpe"] < 1.0  # would be enormous if the bar's return were captured


def test_portfolio_respects_gross_exposure_greedily(prices, bench):
    s = Settings(max_position_pct=0.6, max_gross_exposure=0.8, vol_target=10.0, use_bracket_orders=False)
    probs = {"A": pd.Series(0.9, index=prices.index[300:]), "B": pd.Series(0.8, index=bench.index[300:])}
    bt = portfolio_backtest({"A": prices, "B": bench}, probs, s)
    first = bt.trades.sort_values("entry_date").groupby("symbol").first()
    assert first.loc["A", "size"] == pytest.approx(0.6, rel=1e-6)  # higher P(up) is filled first
    assert first.loc["B", "size"] == pytest.approx(0.2, rel=1e-6)  # only the remaining room
    assert bt.weights.abs().sum(axis=1).iloc[1:4].max() <= 0.8 * 1.1  # ≈ cap (plus price drift)


def test_metrics_basics():
    r = pd.Series([0.01, -0.005] * 200)
    assert sharpe(r) > 0
    assert max_drawdown(pd.Series([1, 1.2, 0.9, 1.3])) == pytest.approx(-0.25)
    strong = pd.Series(np.random.default_rng(0).normal(0.002, 0.01, 1000))
    psr = probabilistic_sharpe(strong)
    assert psr > 0.99
    assert deflated_sharpe(strong, n_trials=100) < psr


def test_alpha_beta_recovers_parameters():
    rng = np.random.default_rng(1)
    b = pd.Series(rng.normal(0.0005, 0.01, 2000))
    s = 0.0002 + 0.5 * b + pd.Series(rng.normal(0, 0.002, 2000))
    ab = alpha_beta(s, b)
    assert ab["beta"] == pytest.approx(0.5, abs=0.03)
    assert ab["alpha_ann"] == pytest.approx(0.0002 * 252, abs=0.02)


def test_position_size_and_kelly():
    s = Settings(p_full=0.65, vol_target=0.2, max_leverage=1.0, kelly_fraction=0.25)
    assert position_size(0.5, 0.2, s) == 0
    assert position_size(0.65, 0.2, s) == pytest.approx(1.0)
    assert position_size(0.65, 0.4, s) == pytest.approx(0.5)  # vol targeting
    assert position_size(float("nan"), 0.2, s) == 0
    assert kelly_fraction(0.55, 0.03, 0.03) == pytest.approx(3.333, rel=1e-3)
    assert kelly_fraction(0.4, 0.03, 0.03) < 0
    assert position_size(0.6, 0.2, s, avg_win=0.02, avg_loss=0.04) == 0  # negative edge → no bet


def test_bracket_prices():
    s = Settings(stop_atr_mult=2, take_profit_atr_mult=3)
    assert bracket_prices(100, 2, s) == (96.0, 106.0)


def test_risk_manager_kill_switch_and_gross():
    rm = RiskManager(Settings(daily_loss_limit_pct=0.03, max_gross_exposure=0.5, max_position_pct=0.1))
    assert rm.account_check(96_000, 100_000).ok is False
    assert rm.account_check(98_000, 100_000).ok is True
    scaled = rm.scale_to_gross({"A": 0.4, "B": 0.4})
    assert sum(scaled.values()) == pytest.approx(0.5)
    assert not rm.order_check("A", 20_000, 100_000, 1e6, "buy").ok  # > 10% of equity
    assert not rm.order_check("A", 5_000, 100_000, 1_000, "buy").ok  # buying power


def test_dotenv_inline_comments_and_env_overrides(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('QS_BROKER=alpaca      # local | alpaca\nQS_HORIZON=10\nQS_P_ENTER="0.6"\n'
                   'APCA_API_BASE_URL=https://paper-api.alpaca.markets\nQS_USE_BRACKET_ORDERS=false\nAPCA_API_KEY_ID=\n')
    for k in ("QS_BROKER", "QS_HORIZON", "QS_P_ENTER", "APCA_API_BASE_URL", "QS_USE_BRACKET_ORDERS", "APCA_API_KEY_ID"):
        monkeypatch.setenv(k, "placeholder")  # registers cleanup of whatever load_dotenv sets
        monkeypatch.delenv(k)
    s = Settings.from_env(env)
    assert s.broker == "alpaca" and s.horizon == 10 and s.p_enter == 0.6
    assert s.use_bracket_orders is False and s.alpaca_paper is True and not s.has_alpaca_keys


def _bars(rows):
    idx = pd.bdate_range("2024-01-01", periods=len(rows))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=idx, dtype=float)


def _history(n=29):
    """Alternating closes: non-zero volatility, true range (and ATR) of exactly 2."""
    return [[100, 101, 99, 99 if i % 2 else 101, 1e6] for i in range(n)] + [[100, 101, 99, 100, 1e6]]


def test_bracket_stop_and_target_fill_like_the_broker():
    # History so ATR/vol exist, then a controlled path after the signal day (index 29).
    base = _history()
    s = Settings(cost_bps=0, slippage_bps=0, stop_atr_mult=2, take_profit_atr_mult=3, vol_target=10.0)
    # ATR of the flat history is 2.0 → stop 96, target 106 from the signal close of 100.
    stop_path = base + [[100, 101, 99, 100, 1e6], [100, 100.5, 95, 97, 1e6], [97, 98, 96.5, 97, 1e6]]
    df = _bars(stop_path)
    prob = pd.Series(0.9, index=df.index[29:30])  # one signal at the close of day 29
    bt = run_backtest(df, prob, s)
    t = bt.trades.iloc[0]
    assert t["entry_price"] == 100 and t["stop"] == pytest.approx(96.0) and t["target"] == pytest.approx(106.0)
    assert t["exit_reason"] == "stop" and t["exit_price"] == pytest.approx(96.0)

    gap_path = base + [[100, 101, 99, 100, 1e6], [100, 101, 99, 100, 1e6], [93, 94, 92, 93, 1e6]]
    bt = run_backtest(_bars(gap_path), prob, s)
    t = bt.trades.iloc[0]
    assert t["exit_reason"] == "stop (gap)" and t["exit_price"] == pytest.approx(93.0)  # gap fills at the open

    tgt_path = base + [[100, 101, 99, 100, 1e6], [100, 107, 99.5, 106.5, 1e6]]
    t = run_backtest(_bars(tgt_path), prob, s).trades.iloc[0]
    assert t["exit_reason"] == "target" and t["exit_price"] == pytest.approx(106.0)


def test_kill_switch_blocks_entries_in_backtest():
    s = Settings(cost_bps=0, slippage_bps=0, vol_target=10.0, daily_loss_limit_pct=0.03,
                 stop_atr_mult=2, take_profit_atr_mult=3)
    rows = _history() + [[100, 101, 99, 100, 1e6],   # day 30: entry at the open (100)
                         [100, 100, 90, 90, 1e6],    # day 31: stop at 96 → session −4%
                         [90, 91, 89, 90, 1e6],      # day 32: flat, no loss
                         [90, 91, 89, 90, 1e6]]      # day 33
    df = _bars(rows)
    prob = pd.Series(0.9, index=df.index[29:33])  # model keeps saying BUY
    bt = run_backtest(df, prob, s)
    entries = list(bt.trades["entry_date"])
    assert bt.trades.iloc[0]["exit_reason"] == "stop"
    assert bt.metrics["kill_switch_days"] == 1
    assert df.index[32] not in entries  # re-entry signal at day 31's close was blocked
    assert df.index[33] in entries      # trading resumes the session after


def test_save_env_updates_in_place(tmp_path, monkeypatch):
    from quantsignal.config import save_env
    env = tmp_path / ".env"
    env.write_text("# comment\nQS_HORIZON=5\nAPCA_API_KEY_ID=old\n")
    for k in ("APCA_API_KEY_ID", "QS_NOTIFY_WEBHOOK_URL", "QS_HORIZON"):
        monkeypatch.setenv(k, "x")  # registers cleanup of the values save_env / from_env set
    monkeypatch.delenv("QS_HORIZON")
    save_env({"APCA_API_KEY_ID": "PKNEW", "QS_NOTIFY_WEBHOOK_URL": "https://hooks.slack.com/a b"}, env)
    text = env.read_text().splitlines()
    assert text[:3] == ["# comment", "QS_HORIZON=5", "APCA_API_KEY_ID=PKNEW"]
    assert text[3] == 'QS_NOTIFY_WEBHOOK_URL="https://hooks.slack.com/a b"'
    assert (env.stat().st_mode & 0o777) == 0o600
    monkeypatch.delenv("APCA_API_KEY_ID")
    assert Settings.from_env(env).alpaca_key_id == "PKNEW"
