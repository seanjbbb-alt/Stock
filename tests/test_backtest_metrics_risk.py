import numpy as np
import pandas as pd
import pytest

from quantsignal.backtest import portfolio_backtest, run_backtest
from quantsignal.config import Settings
from quantsignal.metrics import alpha_beta, deflated_sharpe, max_drawdown, probabilistic_sharpe, sharpe
from quantsignal.risk import RiskManager, bracket_prices, kelly_fraction, position_size


def test_always_long_matches_buy_and_hold_before_costs(prices):
    s = Settings(cost_bps=0, slippage_bps=0, vol_target=10.0, max_leverage=1.0)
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


def test_portfolio_respects_gross_exposure(prices, bench):
    s = Settings(max_position_pct=0.6, max_gross_exposure=0.8, vol_target=10.0)
    probs = {"A": pd.Series(0.9, index=prices.index[300:]), "B": pd.Series(0.9, index=bench.index[300:])}
    bt = portfolio_backtest({"A": prices, "B": bench}, probs, s)
    assert bt.weights.abs().sum(axis=1).max() <= 0.8 + 1e-9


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
                   'APCA_API_BASE_URL=https://paper-api.alpaca.markets\nQS_ALLOW_SHORT=true\nAPCA_API_KEY_ID=\n')
    for k in ("QS_BROKER", "QS_HORIZON", "QS_P_ENTER", "APCA_API_BASE_URL", "QS_ALLOW_SHORT", "APCA_API_KEY_ID"):
        monkeypatch.setenv(k, "placeholder")  # registers cleanup of whatever load_dotenv sets
        monkeypatch.delenv(k)
    s = Settings.from_env(env)
    assert s.broker == "alpaca" and s.horizon == 10 and s.p_enter == 0.6
    assert s.allow_short is True and s.alpaca_paper is True and not s.has_alpaca_keys
