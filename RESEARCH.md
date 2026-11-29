# Research basis: what actually predicts stock returns

This page summarises the academic evidence behind every signal in QuantSignal
and the safeguards against the ways backtests usually lie. It is the "why"
behind the code.

## The honest headline

Liquid stock markets are *close* to efficient. Credible out-of-sample results
for short-horizon direction forecasting are modest: AUCs of roughly 0.52–0.58,
hit rates of 51–56%. Gu, Kelly & Xiu (2020) report monthly out-of-sample R²
below 1% for their best machine-learning models, and that was still
economically large. Anyone claiming 80–90% accuracy is almost certainly looking
at a leaked or overfit backtest.

What does work is combining many small, well-documented effects with a
regularised non-linear model, sizing positions by risk, paying attention to
costs, and **refusing to trade when the evidence is weak**. QuantSignal is
built around that.

## Evidence, signal by signal

| Signal family | What the research found | Key references | Features in this app |
|---|---|---|---|
| **Momentum (3–12 months)** | Past winners keep outperforming. Holds across asset classes and in time-series form. Can crash sharply after market rebounds. | Jegadeesh & Titman (1993, JF); Moskowitz, Ooi & Pedersen (2012, JFE); Asness, Moskowitz & Pedersen (2013, JF); Daniel & Moskowitz (2016, JFE) on crashes | `ret_63…252`, `mom_12_1`, `mom_6_1`, `fib_mom_consensus`, `kalman_slope/snr`, cross-sectional ranks |
| **Short-term reversal (1 day–1 month)** | Last week's or month's losers tend to bounce. | Jegadeesh (1990, JF); Lehmann (1990, QJE) | `ret_1…21`, `rsi_2`, `zscore_20`, `bb_pctb`, `stoch_k` |
| **52-week high** | Stocks near their 52-week high keep outperforming, consistent with anchoring. | George & Hwang (2004, JF) | `dist_52w_high`, `dist_52w_low` |
| **Post-earnings drift** | Prices drift in the direction of the earnings surprise for weeks. The effect is much weaker in large caps today. | Ball & Brown (1968); Bernard & Thomas (1989); Martineau (2022, *Critical Finance Review*) | `earn_surprise`, `days_since_earn`, plus a pre-earnings entry blackout |
| **News sentiment** | Negative words in news predict next-day returns and later earnings. Finance needs its own dictionary. Text-based signals are priced within about 1–2 days. LLM headline scores add information too, though the effect decays. | Tetlock (2007, JF); Tetlock, Saar-Tsechansky & Macskassy (2008, JF); Loughran & McDonald (2011, JF); Ke, Kelly & Xiu (2019, NBER); Araci (2019, FinBERT); Lopez-Lira & Tang (2023) | `sent_mean/min/decay`, `news_count`, `news_abn` (attention), `news_severe`, overlay and veto |
| **Volatility** | Volatility clusters, so it is forecastable. Scaling exposure inversely to volatility raises Sharpe ratios. Low-volatility and low-beta stocks earn high risk-adjusted returns. | Engle (1982); Bollerslev (1986); Moreira & Muir (2017, JF); Ang, Hodrick, Xing & Zhang (2006, JF); Frazzini & Pedersen (2014, JFE) | `ewma_vol`, `vol_21`, `vol_ratio`, `vol_of_vol`, `idio_vol_63`, `beta_63`, plus vol-targeted sizing |
| **Liquidity** | Illiquid stocks earn a premium, and illiquidity shocks depress prices. | Amihud (2002, JFM) | `amihud_21` |
| **Market regime** | Momentum, reversal and risk premia behave differently in bull and bear, calm and turbulent markets. | Cooper, Gutierrez & Hameed (2004, JF); Daniel & Moskowitz (2016) | `mkt_trend_200`, `mkt_ret_21`, `mkt_vol_21`, `rel_str_*`, `corr_63` |
| **Serial dependence / fractal structure** | Weekly returns are not a pure random walk (variance-ratio tests). Evidence of long memory is weak once short-term dependence is accounted for. | Lo & MacKinlay (1988, RFS); Lo (1991, Econometrica); Hurst (1951) | `vr_5`, `autocorr_1`, `hurst_128` |
| **Regime switching (hidden Markov models)** | Returns alternate between persistent calm and turbulent regimes with different means and volatilities. Filtered regime probabilities improve allocation and risk timing. | Hamilton (1989, Econometrica); Ang & Bekaert (2002, RFS); Guidolin & Timmermann (2008, RFS); Kritzman, Page & Turkington (2012, FAJ) | `hmm_p_turb`, `hmm_exp_ret`, `hmm_persist`, `hmm_vol_ratio` for each stock; `mkt_hmm_p_turb`, `mkt_hmm_exp_ret` for the market. A 2-state Gaussian HMM is refit every 63 sessions on a trailing 2-year window and only forward-filtered (causal). |
| **Analyst actions** | Prices drift after recommendation changes: weeks after upgrades, months after downgrades. *Changes* in consensus predict better than levels. Price-target revisions add information. | Womack (1996, JF); Jegadeesh, Kim, Krische & Lee (2004, JF); Brav & Lehavy (2003, JF) | `analyst_net_21/63`, `analyst_pt_net_63`, `analyst_days_since`, `analyst_last`. Timestamps without a time count from the next session. |
| **Sequence structure** | Ordinal-pattern entropy measures how random a series currently is. Nearest-neighbour "analog" forecasting has shown modest skill in FX and equities. | Bandt & Pompe (2002, PRL); Lorenz (1969); Fernández-Rodríguez, Sosvilla-Rivero & Andrada-Félix (1999, IJF) | `perm_entropy`, `mc1_*` / `mc2_*` (Markov chains), `runs_z`, `streak`, `knn_fwd`, `knn_p_up` |
| **Classical technical rules** | Moving-average and breakout rules looked profitable on the DJIA (BLL 1992). After correcting for data snooping across thousands of rules, the edge does not survive out-of-sample. Some chart patterns still carry incremental information. | Brock, Lakonishok & LeBaron (1992, JF); Sullivan, Timmermann & White (1999, JF); Lo, Mamaysky & Wang (2000, JF); Park & Irwin (2007, survey) | `macd_hist`, `adx_14`, `dist_sma_*`, `golden_cross`, `obv_slope_20`, `vol_z_20` (conditioning inputs, not standalone rules) |
| **Fibonacci** | No robust peer-reviewed evidence that Fibonacci ratios predict returns by themselves. Because many traders watch them, price behaviour *at* those levels may still matter. | (no strong positive evidence) | `fib_pos`, `fib_retrace`, `fib_near_dist_atr`, `fib_golden_zone`, `fib_bounce`, Fibonacci-period EMA ribbon (8/13/21/34/55/89/144), Fibonacci look-back momentum, golden-ratio band. Check the permutation importance to see whether they earn their place on your data. |

## Why gradient-boosted trees, and not an LSTM?

- **Gu, Kelly & Xiu (2020, RFS)** compared linear models, penalised
  regressions, random forests, boosted trees and neural networks on the US
  cross-section. Shallow trees and small networks won because they capture
  **interactions**, for example momentum behaving differently in high- versus
  low-volatility regimes. Heavy regularisation was essential.
- **Fischer & Krauss (2018, EJOR)** found LSTMs beat random forests on daily
  S&P 500 direction *before 2010*. The excess returns then largely
  disappeared, consistent with the edge being arbitraged away.
- Deep sequence models need far more data than one stock's ~2,500 daily bars
  and are easy to overfit. QuantSignal gets sequence information from explicit,
  testable features instead (Markov transitions, analogs, entropy, runs,
  Kalman trend). It feeds them to a depth-3 gradient-boosted ensemble blended
  with a strongly regularised logistic regression, and pools symbols so the
  model sees tens of thousands of examples.

## How backtests lie, and the safeguard against each

| Trap | What goes wrong | Safeguard here |
|---|---|---|
| Lookahead bias | Features silently use future data (centred windows, repainting zig-zags, full-sample normalisation, partial intraday bars) | All features are trailing-window. A unit test recomputes every feature on truncated history and asserts identical values. Today's partial bar is dropped before 16:15 New York time. |
| News timing | Using a headline before the market could trade on it | Headlines after 16:00 ET are assigned to the next session (tested) |
| Overlapping labels | A 5-day label at day t overlaps with t+1…t+4, so random K-fold leaks | Purged walk-forward with an embargo equal to the horizon (López de Prado 2018, *Advances in Financial ML*) |
| In-sample evaluation | Reporting fit instead of forecast skill | Every backtest trade uses a model trained only on earlier data |
| Ignoring costs and fills | Trading at a close you could not have known | Fills at the **next open**, overnight gap held at the old exposure, commission and slippage on every change |
| Backtest ≠ live rules | A backtest that ignores stop-losses, targets, gaps and allocation rules tests a different strategy from the one that trades | The event-driven simulator applies the live rules: GTC bracket legs filling intraday or at the open on gaps (stop assumed first if both hit), greedy allocation by probability within the exposure cap, the order limit, and the kill-switch |
| Overconfident probabilities | "60%" signals that win only 52% of the time lead to oversized bets | Nested Platt calibration; reliability curves; expected calibration error |
| Never checking live | A good backtest is only a hypothesis | Every forecast is logged and graded once its horizon passes (Track record / `scorecard`) |
| Mistaking beta for skill | A long-only strategy on a rising stock shows a positive Sharpe with zero skill | Timing alpha: strategy returns are regressed on buy-and-hold, and the gate requires positive alpha |
| Data snooping and multiple testing | Try 100 variants, report the best | Probabilistic and Deflated Sharpe Ratio (Bailey & López de Prado 2012, 2014). Set `QS_N_TRIALS` to the number of variants you really tried. Harvey, Liu & Zhu (2016) argue new factors need t > 3. |
| Survivorship bias | Testing only today's winners | Scan a broad, pre-defined universe rather than hand-picked recent winners |

## Turning scores into honest probabilities

A model can rank stocks well and still state badly calibrated
probabilities. Tree ensembles and blends are often over- or under-confident
(Niculescu-Mizil & Caruana 2005). Entry thresholds and Kelly sizing assume
P(up) means what it says, so QuantSignal applies **Platt scaling** (Platt
1999), σ(a·logit(p)+b). It is fitted **only on earlier folds'
out-of-sample predictions** whose labels had resolved before the current
fold began. Live forecasts use a calibrator fitted on all out-of-sample
history. Two parameters keep it stable on noisy labels; it falls back to the
identity when evidence is thin and never inverts a model.

The expected calibration error is reported raw vs calibrated, and the
Backtest tab shows the reliability curve. Ranking skill for the gate is the
mean of per-fold AUCs, which calibration cannot change.

## Measuring which signals work: the Research Lab

Feature importance from a single model can mislead when features overlap:
the model can lean on either of two correlated features. The Research Lab
instead runs full walk-forward experiments:

- **leave-one-family-out:** does removing family X reliably lower AUC?
- **family-only:** does X alone beat a coin flip?

AUC is computed on within-fold rank-normalised predictions, so folds pool
cleanly. Uncertainty comes from a **paired moving-block bootstrap** over
dates (Künsch 1989), with 21-session blocks preserving autocorrelation and
cross-stock correlation. A family "adds value" only if the whole 90% interval
is below zero when it is removed.

The number of experiments feeds the Deflated Sharpe Ratio. Testing many
variants and keeping the winner is exactly the multiple-testing trap.

## Reacting to news intraday

Bad-news stocks keep drifting down for months, while big moves without news
tend to reverse (Chan 2003, JFE). The news monitor therefore closes positions
on severe negative events (bankruptcy, fraud/SEC probes, guidance or dividend
cuts, delistings, halts, regulatory rejections) within its polling interval.

Busse & Green (2002, JFE) found prices incorporate televised news within
minutes, so a polling bot will rarely capture the initial jump. Positive-news
entries are therefore off by default, gated by the skill gate, and sized like
any other trade. The monitor's value is risk control and the documented
multi-day drift, not speed.

## The skill gate

A symbol becomes **tradable** only if all of these hold:

1. pooled out-of-sample AUC ≥ `min_oos_auc` (0.52), measured as the mean of
   per-fold AUCs;
2. the symbol's own out-of-sample AUC ≥ 0.50;
3. its after-cost out-of-sample Sharpe ≥ `min_oos_sharpe` (0.30);
4. positive timing alpha against buy-and-hold;
5. at least `min_oos_trades` (8) out-of-sample trades;
6. no severe-news veto in the last `news_lookback_days`;
7. not within `earnings_blackout_days` of a scheduled report.

On a pure random walk the gate correctly refuses to trade (see
`tests/test_model_and_engine.py`).

## Sizing and risk

- **Conviction × volatility target.** Exposure grows with P(up) between 0.5
  and `p_full`, then is scaled by `vol_target / realised_vol` (Moreira & Muir
  2017).
- **Fractional Kelly cap** (Kelly 1956; Thorp). f* = (pW − (1−p)L)/(WL),
  using average win and loss from *already closed* out-of-sample trades. A
  quarter of f* is used because p is estimated with error.
- **Per-position and gross caps.** New entries are filled best probability
  first until the gross cap is reached, identically in backtest and live.
- **Daily loss kill-switch.** It checks today's P&L and the last completed
  session, since a pre-market run sees no intraday P&L.
- **Bracket orders** (ATR stop-loss + ATR take-profit), sent **GTC** so the
  protective legs survive overnight at the broker even if the app is off.

## Results on real market data

All eight configurations below were run with the full pipeline on real
Yahoo Finance data (prices, news, earnings and analyst history), from 2015
to November 2026. Settings: purged walk-forward, calibrated probabilities,
next-open fills, ATR brackets, 1 bp fees + 5 bp slippage per side.
"Alpha" is the portfolio's return not explained by holding the same stocks
equal-weighted, with its t-statistic.

| Universe | Horizon | Target | AUC (mean of folds) | Hit rate at P≥0.55 vs base rate | Alpha / yr (t) |
|---|---|---|---|---|---|
| 10 mega-caps | 5 d | goes up | 0.511 | 56.9% vs 57.1% | −2.2% (−1.73) |
| 10 mega-caps | 5 d | beats SPY | 0.507 | 52.7% vs 52.7% | −0.6% (−0.75) |
| 10 mega-caps | 21 d | goes up | 0.548 | 61.8% vs 62.1% | −1.6% (−1.15) |
| 10 mega-caps | 21 d | beats SPY | 0.512 | 55.3% vs 54.2% | +1.1% (0.84) |
| 30 large-caps | 5 d | goes up | 0.521 | 56.3% vs 56.1% | −0.9% (−0.45) |
| 30 large-caps | 5 d | beats SPY | 0.506 | 51.7% vs 51.1% | −2.7% (−2.47) |
| 30 large-caps | 21 d | goes up | 0.535 | 59.7% vs 60.3% | −2.2% (−1.02) |
| 30 large-caps | 21 d | beats SPY | 0.495 | 51.7% vs 51.8% | −1.9% (−1.08) |

**Reading it.** No configuration shows significant timing skill. The best
alpha (+1.1%/yr, t = 0.84) is well within chance, all the more so as the
best of eight tries.

- A hit rate of 57–62% sounds impressive but is just the market's upward
  drift: *any* 5- or 21-day window in this period rose 51–62% of the time.
- Every strategy had a lower Sharpe ratio than buy-and-hold (Sharpe
  0.49–1.10 vs 1.18 for buy-and-hold) because it sat partly in cash during a
  strong bull market.

This matches the literature: for the most liquid, most-analysed stocks,
short-horizon direction from public information is close to unpredictable,
and documented anomalies are weakest there (McLean & Pontiff 2016).

**What this changed in the app.** Under the original per-symbol gate, three
of the configurations would have traded 3, 8 and 7 stocks even though the
portfolio's alpha was negative. With 10–30 stocks, some always look good by
luck. The gate now first requires *model-level* evidence:

- a block-bootstrap 90% AUC interval above 0.5
- portfolio alpha with t ≥ 1.65

With those checks, all eight configurations are correctly marked **NO
EDGE**. Unproven signals are shown as "NO EDGE" rather than "BUY", so nobody
mistakes the model's lean for a recommendation.

**What might still work** (untested here, so treat it as a hypothesis for
the Research Lab and Track record):

- smaller, less-covered stocks, where many anomalies concentrate (Hou, Xue
  & Zhang 2020), though they cost more to trade
- news sentiment trained on years of Alpaca news history
- longer holding periods

The app will only trade one of these once its evidence passes the same
gate.

## What no app can do

- **Guarantee profits.** Edges decay as they become known (McLean & Pontiff
  2016, JF: anomaly returns fall about 30–60% after publication).
- **Prevent gap losses.** A stop can fill well below its price after
  overnight news.
- **Forecast regime breaks** (crashes, policy shocks) that are absent from the
  training data.

**Recommended path:** scan a broad universe → check pooled AUC, IC and the
Deflated Sharpe with an honest `n_trials` → paper trade for 2–3 months →
compare live hit rate and slippage with the backtest → only then risk small
real money.
