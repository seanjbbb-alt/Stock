import numpy as np
import pandas as pd
import pytest

from quantsignal.features import build_features
from quantsignal.features.fibonacci import (current_levels, fibonacci_sequence,
                                            retracement_levels, rolling_swings)
from quantsignal.features.quant import permutation_entropy, rolling_hurst
from quantsignal.features.sequences import markov_features, streaks


@pytest.mark.parametrize("cut", [700, 1100, 1599])
def test_features_have_no_lookahead(prices, bench, cut):
    """Features at row t must be identical whether or not the future exists."""
    full = build_features(prices, 5, bench=bench)
    part = build_features(prices.iloc[:cut], 5, bench=bench.iloc[:cut])
    a, b = full.iloc[cut - 1], part.iloc[-1]
    both_nan = a.isna() & b.isna()
    close = np.isclose(a.fillna(0), b.fillna(0), rtol=1e-6, atol=1e-9)
    leaky = a.index[~(both_nan | close)].tolist()
    assert leaky == []


def test_feature_matrix_is_finite(prices, bench):
    f = build_features(prices, 5, bench=bench)
    assert not np.isinf(f.to_numpy()).any()
    assert f.iloc[-300:].drop(columns=[c for c in f if c.startswith(("sent_", "news_", "earn_", "days_", "analyst_"))]).notna().mean().min() > 0.95


def test_fibonacci_sequence():
    assert fibonacci_sequence(8) == [1, 2, 3, 5, 8, 13, 21, 34]
    assert fibonacci_sequence(5, (0, 1)) == [0, 1, 1, 2, 3]


def test_retracement_levels_uptrend_and_downtrend():
    up = retracement_levels(200.0, 100.0, uptrend=True)
    assert up[0.0] == 200 and up[1.0] == 100
    assert up[0.618] == pytest.approx(138.2)
    down = retracement_levels(200.0, 100.0, uptrend=False)
    assert down[0.382] == pytest.approx(138.2)


def test_rolling_swings_are_causal_and_correct():
    idx = pd.bdate_range("2024-01-01", periods=6)
    high = pd.Series([1, 5, 2, 3, 4, 2.0], idx)
    low = pd.Series([0.5, 4, 1, 2, 3, 1.5], idx)
    sh, sl, sh_age, sl_age = rolling_swings(high, low, 3)
    assert np.isnan(sh.iloc[1])
    assert sh.iloc[2] == 5 and sh_age.iloc[2] == 1
    assert sl.iloc[2] == 0.5 and sl_age.iloc[2] == 2
    assert sh.iloc[5] == 4 and sl.iloc[5] == 1.5


def test_current_levels(prices):
    lv = current_levels(prices, 89)
    assert lv["swing_high"] >= lv["swing_low"]
    assert set(lv["retracements"]) == {0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0}


def test_hurst_distinguishes_trend_from_noise():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=1500)
    rw = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, 1500))), idx)
    mr = pd.Series(np.exp(0.05 * np.sin(np.arange(1500) / 2) + rng.normal(0, 0.002, 1500)), idx)
    h_rw = rolling_hurst(rw, 256).dropna().mean()
    h_mr = rolling_hurst(mr, 256).dropna().mean()
    assert 0.4 < h_rw < 0.6
    assert h_mr < h_rw - 0.1


def test_permutation_entropy_bounds():
    idx = pd.bdate_range("2020-01-01", periods=400)
    noise = pd.Series(np.random.default_rng(1).normal(size=400), idx)
    trend = pd.Series(np.arange(400, dtype=float), idx)
    assert permutation_entropy(noise, 3, 63).dropna().mean() > 0.95
    assert permutation_entropy(trend, 3, 63).dropna().max() < 0.05


def test_markov_learns_alternation():
    states = np.array([0, 2] * 300, dtype=float)  # down, up, down, up …
    mf = markov_features(states, 3, order=1, window=200)
    assert mf["mc_p_up"].iloc[-2] > 0.9  # current state down (index -2 is 0) → next up
    assert mf["mc_p_down"].iloc[-1] > 0.9


def test_streaks():
    r = pd.Series([0.1, 0.2, -0.1, -0.2, -0.3, 0.0, 0.1])
    assert streaks(r).tolist() == [1, 2, -1, -2, -3, 0, 1]


def test_hmm_scan_matches_naive_filter_and_recovers_regimes():
    from quantsignal.features.regime import HMMParams, fit_hmm, forward_filter
    rng = np.random.default_rng(1)
    A = np.array([[0.98, 0.02], [0.05, 0.95]])
    mu, sd = np.array([0.0006, -0.001]), np.array([0.008, 0.025])
    s = np.zeros(3000, int)
    for t in range(1, 3000):
        s[t] = rng.choice(2, p=A[s[t - 1]])
    x = rng.normal(mu[s], sd[s])
    p = HMMParams(np.array([0.5, 0.5]), A, mu, sd ** 2)
    alpha, ll, *_ = forward_filter(x[:300], p)
    naive, ll_naive = np.zeros((300, 2)), 0.0
    for t in range(300):  # textbook recursion
        b = np.exp(-0.5 * (np.log(2 * np.pi * p.var) + (x[t] - p.mu) ** 2 / p.var))
        a_t = (p.pi if t == 0 else naive[t - 1] @ A) * b
        ll_naive += np.log(a_t.sum())
        naive[t] = a_t / a_t.sum()
    assert np.allclose(alpha, naive, atol=1e-12) and ll == pytest.approx(ll_naive)
    fit = fit_hmm(x)
    assert np.sqrt(fit.var) == pytest.approx(sd, rel=0.15)
    assert np.diag(fit.A) == pytest.approx(np.diag(A), abs=0.03)
    filt, *_ = forward_filter(x, fit)
    assert ((filt[:, 1] > 0.5) == (s == 1)).mean() > 0.88


def test_regime_features_present_and_bounded(prices, bench):
    f = build_features(prices, 5, bench=bench)
    for col in ("hmm_p_turb", "hmm_exp_ret", "hmm_persist", "mkt_hmm_p_turb"):
        assert col in f.columns
    p = f["hmm_p_turb"].dropna()
    assert len(p) > 900 and p.between(0, 1).all()


def test_analyst_actions_alignment_and_counts():
    from quantsignal.data.analysts import normalize_analyst_actions
    from quantsignal.features.events import analyst_features
    raw = pd.DataFrame({
        "Firm": ["A", "B", "C", "D"], "ToGrade": ["Buy", "Sell", "Buy", "Hold"],
        "FromGrade": ["Hold", "Hold", "Hold", "Buy"], "Action": ["up", "down", "up", "main"],
        "priceTargetAction": ["Raises", "Lowers", "", "Maintains"],
        "currentPriceTarget": [120, 80, 110, 100], "priorPriceTarget": [100, 90, 100, 100],
    }, index=pd.DatetimeIndex(["2024-03-05 00:00", "2024-03-06 08:00", "2024-03-06 12:00", "2024-03-07 00:00"],
                              name="GradeDate"))
    acts = normalize_analyst_actions(raw)
    assert list(acts["action"]) == ["up", "down", "up", "main"]
    idx = pd.bdate_range("2024-03-04", periods=8)  # Mon 4th .. Wed 13th
    f = analyst_features(idx, acts)
    assert f.loc["2024-03-05"].isna().all()  # midnight stamp → tradable from the next session
    # 06 Mar: upgrade from 05 Mar (midnight→06) + pre-open downgrade on 06 → net 0
    assert f.loc["2024-03-06", "analyst_net_21"] == 0
    assert f.loc["2024-03-07", "analyst_net_21"] == 1  # 12:00 upgrade counts from the 7th
    assert f.loc["2024-03-07", "analyst_pt_net_63"] == 1  # +1 raise, −1 lower, +1 (110 > 100)
    assert f["analyst_days_since"].loc["2024-03-13"] == 4


def test_normalize_analyst_actions_handles_empty():
    from quantsignal.data.analysts import normalize_analyst_actions
    from quantsignal.features.events import analyst_features
    empty = normalize_analyst_actions(None)
    assert empty.empty
    assert analyst_features(pd.bdate_range("2024-01-01", periods=5), empty).isna().all().all()
