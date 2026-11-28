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
| Mistaking beta for skill | A long-only strategy on a rising stock shows a positive Sharpe with zero skill | Timing alpha: strategy returns are regressed on buy-and-hold, and the gate requires positive alpha |
| Data snooping and multiple testing | Try 100 variants, report the best | Probabilistic and Deflated Sharpe Ratio (Bailey & López de Prado 2012, 2014). Set `QS_N_TRIALS` to the number of variants you really tried. Harvey, Liu & Zhu (2016) argue new factors need t > 3. |
| Survivorship bias | Testing only today's winners | Scan a broad, pre-defined universe rather than hand-picked recent winners |

## The skill gate

A symbol becomes **tradable** only if all of these hold:

1. pooled out-of-sample AUC ≥ `min_oos_auc` (0.52);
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
- **Per-position and gross caps**, a **daily loss kill-switch**, and
  **bracket orders** (ATR stop-loss + ATR take-profit) held at the broker, so
  every position is protected even if the app is off.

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
