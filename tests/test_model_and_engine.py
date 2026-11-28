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
