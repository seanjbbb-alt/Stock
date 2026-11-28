from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantsignal.ledger import load, record, score


def _uni(day, probs, close=100.0):
    analyses = {s: SimpleNamespace(symbol=s, last_date=pd.Timestamp(day), last_close=close, prob_model=p,
                                   prob_final=p, recommendation="BUY" if p >= 0.55 else "HOLD", tradable=True)
                for s, p in probs.items()}
    wf = SimpleNamespace(metrics={"precision_at_55": 0.56, "auc_folds": 0.55})
    return SimpleNamespace(analyses=analyses, wf=wf)


def test_record_dedupes_same_day(settings):
    record(_uni("2024-06-03", {"AAA": 0.6}), settings)
    record(_uni("2024-06-03", {"AAA": 0.7}), settings)  # rerun same day → replaces
    record(_uni("2024-06-04", {"AAA": 0.4}), settings)
    led = load(settings)
    assert len(led) == 2
    assert led.loc[led["as_of"] == "2024-06-03", "prob_final"].item() == pytest.approx(0.7)


def test_score_grades_only_matured_forecasts(settings):
    idx = pd.bdate_range("2024-06-03", periods=12)
    up = pd.DataFrame({"close": np.linspace(100, 111, 12)}, index=idx)  # rises every day
    down = pd.DataFrame({"close": np.linspace(100, 89, 12)}, index=idx)  # falls every day
    for d in idx[:8]:
        record(_uni(d, {"UP": 0.62, "DOWN": 0.62}), settings)
    record(_uni(idx[-1], {"UP": 0.62}), settings)  # too recent to grade
    sc = score(settings, lambda s: up if s == "UP" else down)
    h = settings.horizon
    graded_days = sum(1 for i in range(8) if i + h < 12)
    assert sc.metrics["n"] == 2 * graded_days
    assert sc.metrics["hit_rate"] == pytest.approx(0.5)  # right on UP, wrong on DOWN
    assert sc.metrics["buy_signals"] == 2 * graded_days
    assert sc.metrics["buy_avg_return"] == pytest.approx(sc.matured["fwd_return"].mean())
    assert len(sc.pending) == 1 + 2 * (8 - graded_days)
    per = sc.per_symbol.set_index("symbol")
    assert per.loc["UP", "hit_rate"] == 1.0 and per.loc["DOWN", "hit_rate"] == 0.0


def test_score_without_history(settings):
    sc = score(settings, lambda s: None)
    assert sc.metrics["n"] == 0 and sc.notes
