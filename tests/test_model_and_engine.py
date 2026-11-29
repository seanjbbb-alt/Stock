import numpy as np
import pandas as pd

from quantsignal.data.prices import synthetic_ohlcv
from quantsignal.model import purged_walk_forward
from quantsignal.signals import SignalEngine


def test_purged_splits_respect_embargo():
    dates = pd.bdate_range("2015-01-01", periods=1000)
    for train, test in purged_walk_forward(dates, 5, 400, embargo=5):
        gap = dates.get_loc(test[0]) - dates.get_loc(train[-1])
        assert gap > 5  # labels of the last train day end before the test block
        assert train[-1] < test[0]


def _engine(settings, strength):
    return SignalEngine(settings,
                        price_fn=lambda s: synthetic_ohlcv(s, n=1800, end="2024-12-31", signal_strength=strength),
                        news_fn=lambda s, h: [], earnings_fn=lambda s: None)


def test_random_walk_has_no_edge_and_is_not_tradable(settings):
    uni = _engine(settings, 0.0).run(["RWA", "RWB", "RWC"])
    assert uni.wf.metrics["auc"] < 0.53
    assert not any(a.tradable for a in uni.analyses.values())
    assert all("NO PROVEN EDGE" in " ".join(a.reasons) for a in uni.analyses.values())


def test_planted_signal_is_detected(settings):
    uni = _engine(settings, 0.6).run(["SIGA", "SIGB", "SIGC"])
    assert uni.wf.metrics["auc"] > 0.6
    assert uni.wf.metrics["ic"] > 0.15
    assert any(a.tradable for a in uni.analyses.values())
    for a in uni.analyses.values():
        assert 0 <= a.prob_final <= 1
        assert a.drivers and a.fib["swing_high"] >= a.fib["swing_low"]
    # OOS predictions only exist after the first training window.
    first_oos = uni.wf.oos.index.get_level_values("date").min()
    assert first_oos > pd.bdate_range(end="2024-12-31", periods=1800)[settings.min_train_days - 1]


def test_news_overlay_and_veto(settings):
    from quantsignal.data.news import NewsItem
    now = pd.Timestamp.now(tz="UTC")
    bad = [NewsItem(now - pd.Timedelta(hours=2), "SEC launches fraud investigation into company")]
    eng = SignalEngine(settings,
                       price_fn=lambda s: synthetic_ohlcv(s, n=1800, signal_strength=0.6),
                       news_fn=lambda s, h: list(bad) if s == "VETO" else [],
                       earnings_fn=lambda s: None)
    uni = eng.run(["VETO", "CLEAN", "OTHER"])
    a = uni.analyses["VETO"]
    assert uni.sentiment_mode == "overlay"
    assert a.veto and not a.tradable and a.target_size == 0
    assert a.prob_final < a.prob_model  # negative headline shifts P(up) down
    assert uni.analyses["CLEAN"].prob_final == uni.analyses["CLEAN"].prob_model


def test_sentiment_becomes_trained_feature_with_news_history(settings):
    from quantsignal.data.news import NewsItem
    heads = ["Company beats estimates", "Shares fall after downgrade", "Company announces product"]

    def history(sym, hist):
        idx = synthetic_ohlcv(sym, n=1800, end="2024-12-31").index
        return [NewsItem(pd.Timestamp(d).tz_localize("America/New_York") + pd.Timedelta(hours=10), heads[i % 3])
                for i, d in enumerate(idx[::2])]

    eng = SignalEngine(settings, price_fn=lambda s: synthetic_ohlcv(s, n=1800, end="2024-12-31"),
                       news_fn=history, earnings_fn=lambda s: None)
    uni = eng.run(["NA", "NB", "NC"])
    assert uni.sentiment_mode == "trained"
    assert "sent_decay" in uni.model.features
    a = uni.analyses["NA"]
    assert a.prob_final == a.prob_model  # no overlay: news is already inside the model


def test_platt_calibrator_fixes_underconfidence_and_falls_back_to_identity():
    from quantsignal.metrics import expected_calibration_error
    from quantsignal.model import PlattCalibrator
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.2, 0.8, 20000)
    y = (rng.uniform(size=true_p.size) < true_p).astype(float)
    shrunk = 0.5 + 0.3 * (true_p - 0.5)  # under-confident model
    cal = PlattCalibrator().fit(shrunk, y)
    assert cal.a > 2.0
    assert expected_calibration_error(cal.transform(shrunk), y) < expected_calibration_error(shrunk, y) / 3
    # No skill → identity, never an inverted mapping.
    noise = rng.uniform(0.4, 0.6, 5000)
    flat = PlattCalibrator().fit(noise, rng.integers(0, 2, 5000))
    assert flat.a > 0
    assert PlattCalibrator().fit(noise[:50], y[:50]).is_identity  # too few samples


def test_walk_forward_calibration_is_nested(settings):
    uni = _engine(settings, 0.6).run(["CALA", "CALB", "CALC"])
    oos, folds = uni.wf.oos, uni.wf.folds
    first_fold = oos[oos["fold"] == oos["fold"].min()]
    assert np.allclose(first_fold["prob"], first_fold["prob_raw"])  # nothing earlier to calibrate on
    assert any(f["calib_slope"] != 1.0 for f in folds[1:])
    assert "ece" in uni.wf.metrics and np.isfinite(uni.wf.metrics["ece"])
    assert uni.wf.calibrator is not None
    a = uni.analyses["CALA"]
    assert np.isclose(a.prob_model, uni.wf.calibrator.transform([a.prob_raw])[0])


def test_model_level_gate_blocks_lucky_symbols():
    from types import SimpleNamespace
    from quantsignal.config import Settings
    from quantsignal.signals import model_evidence
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=400)
    idx = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"])
    noise = pd.DataFrame({"prob": rng.uniform(0.4, 0.6, len(idx)), "y": rng.integers(0, 2, len(idx)).astype(float),
                          "fold": np.repeat(np.arange(4), len(idx) // 4)}, index=idx)
    noise["prob_raw"] = noise["prob"]
    wf = SimpleNamespace(oos=noise, metrics={"auc_folds": 0.53})
    lucky_portfolio = SimpleNamespace(metrics={"alpha_ann": 0.01, "alpha_t": 0.8})
    ev = model_evidence(wf, lucky_portfolio, Settings())
    assert not ev["ok"]
    assert any("not significantly positive" in r for r in ev["reasons"])
    assert any("coin flip" in r for r in ev["reasons"])
    lo, hi = ev["auc_ci"]
    assert lo < 0.5 < hi


def test_planted_signal_passes_model_level_gate(settings):
    uni = _engine(settings, 0.6).run(["EVA", "EVB", "EVC"])
    assert uni.evidence["ok"], uni.evidence["reasons"]
    assert uni.evidence["auc_ci"][0] > 0.5 and uni.evidence["alpha_t"] >= 1.65


def test_unproven_signals_are_displayed_as_no_edge(settings):
    uni = _engine(settings, 0.0).run(["NEA", "NEB", "NEC"])
    assert set(uni.table()["signal"]) == {"NO EDGE"}
    assert all(a.recommendation in {"STRONG BUY", "BUY", "HOLD", "SELL", "STRONG SELL"} for a in uni.analyses.values())
