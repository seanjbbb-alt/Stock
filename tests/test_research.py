import numpy as np
import pandas as pd

from quantsignal.data.prices import synthetic_ohlcv
from quantsignal.model import Dataset
from quantsignal.research import build_experiments, family_of, run_research


def test_family_assignment():
    assert family_of("mkt_hmm_p_turb") == "HMM regimes"
    assert family_of("mkt_vol_21") == "Market context"
    assert family_of("vol_21") == "Quant math"
    assert family_of("vol_z_20") == "Momentum & technical"
    assert family_of("cs_rank_ret_21") == "Cross-sectional ranks"
    assert family_of("fib_golden_zone") == "Fibonacci"
    assert family_of("mc2_p_up") == "Sequences (Markov, analog, runs)"
    assert family_of("analyst_net_21") == "Earnings & analysts"


def test_build_experiments_counts():
    exps = build_experiments(["ret_5", "rsi_14", "fib_pos", "hmm_p_turb"])
    kinds = [e.kind for e in exps]
    assert kinds.count("baseline") == 1 and kinds.count("without") == 3 and kinds.count("only") == 3


def test_research_finds_the_informative_family_and_rejects_noise(settings):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=900)
    syms = ["AAA", "BBB", "CCC"]
    idx = pd.MultiIndex.from_product([dates, syms], names=["date", "symbol"])
    signal = rng.normal(size=len(idx))
    X = pd.DataFrame({"ret_5": signal, "rsi_14": signal + rng.normal(0, 1, len(idx)),
                      "fib_pos": rng.normal(size=len(idx)), "fib_retrace": rng.normal(size=len(idx))}, index=idx)
    y = pd.Series((0.8 * signal + rng.normal(size=len(idx)) > 0).astype(float), index=idx)
    fwd = pd.Series(np.where(y == 1, 0.01, -0.01), index=idx)
    prices = {s: synthetic_ohlcv(s, n=900, end=str(dates[-1].date())) for s in syms}
    s = settings.__class__(**{**settings.__dict__, "n_splits": 3, "min_train_days": 300})
    res = run_research(Dataset(X, y, fwd), prices, s, include_only=True, n_boot=60)
    t = res.table.set_index("experiment")
    assert t.loc["All features", "verdict"] == "model beats coin-flip"
    assert t.loc["Without Momentum & technical", "verdict"] == "adds value (removing it hurts)"
    assert t.loc["Without Momentum & technical", "ci_high"] < 0
    assert t.loc["Only Fibonacci", "verdict"] in {"no reliable signal", "worse than coin-flip"}
    assert t.loc["Only Momentum & technical", "verdict"] == "standalone signal"
    assert res.n_trials == 5
