# QuantSignal

Stock direction forecasting with automatic order execution.

QuantSignal estimates **the probability that a stock closes higher in N
trading days** (default 5). It combines, in one validated model:

- **Technical:** multi-horizon momentum and reversal, RSI, MACD, Bollinger,
  ADX, 52-week high, volume and OBV
- **Fibonacci:** causal swing retracements (23.6–78.6%), golden zone, level
  bounces, Fibonacci-period EMA ribbon (8…144), Fibonacci look-back momentum
- **Quantitative math:** Hurst exponent, variance ratio, Kalman-filter trend,
  EWMA volatility and vol-of-vol, permutation entropy, skew and kurtosis,
  Amihud illiquidity, beta and relative strength
- **Sequence models:** order-1 and order-2 Markov chains over return states,
  a 2-state hidden Markov regime model (calm vs turbulent) for each stock and
  the market, nearest-neighbour analog forecasting, runs test, streaks
- **Company news:** finance-specific sentiment (Loughran-McDonald style, or
  optional FinBERT), event detection (earnings beat or miss, guidance,
  downgrades, SEC probes, bankruptcy), and a severe-news veto
- **Earnings and analysts:** post-earnings-announcement drift features, a
  pre-earnings entry blackout, and analyst upgrade/downgrade and price-target
  revision history

Probabilities are **calibrated**: when it says 60%, about 60% of those
stocks should rise.

It then **places orders**: bracket orders (entry + ATR stop-loss + ATR
take-profit, good-till-cancelled) through **Alpaca** (paper or live) or an
offline local paper account. Risk controls include volatility targeting,
fractional Kelly, position and exposure caps, and a daily loss kill-switch.

Around that core:

- **Research Lab** tests which feature families actually predict on your
  stocks, with confidence intervals
- **Track record** grades every past forecast against what really happened
- **News monitor** exits a position within minutes of severe bad news and
  sends alerts to Slack, Discord or Telegram
- **Docker Compose** runs the dashboard, the daily trader and the monitor
  24/7

> **Read this first.** No software can guarantee stock-market profits.
> QuantSignal is built to find *small, statistically verified* edges and to
> **refuse to trade when it can't prove one**. Every result shown is out of
> sample and after costs. Paper trade before using real money. See
> [RESEARCH.md](RESEARCH.md) for the evidence and its limits.

## Start here

- **Get it:** download this repository with the green **Code → Download
  ZIP** button, or `git clone` it.
- **Run it:**
  - Windows: double-click **`start.bat`**
  - Mac: double-click **`start.command`**
  - Linux: run **`./start.sh`**

  The first run installs everything into a private `.venv` folder; then the
  dashboard opens at http://localhost:8501. Step-by-step guide for
  non-programmers: **[GETTING_STARTED.md](GETTING_STARTED.md)**.
- **Practise trading:** in the sidebar, open **🔑 Connect your accounts**,
  paste free Alpaca *paper* keys, and set Broker to **alpaca**.

![Scanner on real market data](docs/images/scanner.png)

## What to expect: results on real market data

The full pipeline was run on real Yahoo Finance data from 2015 to November
2026, out of sample and after costs, in eight configurations:

- 10 mega-caps and 30 large-caps
- 5- and 21-day horizons
- "goes up" and "beats SPY" targets

**None showed statistically significant timing skill.**

- Accuracy (AUC) ranged from 0.495 to 0.548.
- Portfolio alpha versus simply holding the same stocks ranged from −2.7%
  to +1.1% per year; the best had a t-statistic of 0.84.

So for these stocks the app shows **NO EDGE** and stays out of the market.
That is the system working: for liquid large caps, short-horizon direction
from public data is close to unpredictable, and most apps that claim
otherwise are showing in-sample or overfit results.

The same run exposed a flaw in an earlier version of the skill gate: a few
stocks always pass per-stock checks by chance. The model as a whole must now
prove skill before any stock can trade. Full table and discussion:
[RESEARCH.md](RESEARCH.md#results-on-real-market-data).

Use the **Research Lab** and **Track record** to test other universes,
horizons and settings, honestly, before risking money.

![Symbol view with Fibonacci retracements](docs/images/symbol.png)

## Quick start

```bash
pip install -r requirements.txt        # or: pip install -e .

# Offline demo (synthetic data, places local paper orders)
python -m quantsignal demo

# Dashboard
streamlit run app.py

# Command line
python -m quantsignal scan AAPL MSFT NVDA AMZN GOOGL META JPM XOM
python -m quantsignal analyze NVDA --peers AMD AVGO MSFT
python -m quantsignal backtest AAPL MSFT NVDA
python -m quantsignal news TSLA
python -m quantsignal trade AAPL MSFT NVDA --dry-run          # plan only
python -m quantsignal trade AAPL MSFT NVDA                    # local paper account
python -m quantsignal trade AAPL MSFT NVDA --broker alpaca    # Alpaca PAPER orders
python -m quantsignal research AAPL MSFT NVDA AMZN GOOGL      # which signal families work?
python -m quantsignal scorecard                               # live track record
python -m quantsignal watch AAPL MSFT NVDA --broker alpaca    # intraday news monitor
```

Market data comes from Yahoo Finance by default (no key needed).

## Placing real orders (Alpaca)

1. Create a free account at [alpaca.markets](https://alpaca.markets) and
   generate **paper** API keys.
2. `cp .env.example .env` and fill in `APCA_API_KEY_ID` and
   `APCA_API_SECRET_KEY`. The keys also unlock **years of historical news**
   (Benzinga feed), so news sentiment becomes a *trained* feature instead of
   a heuristic overlay.
3. Paper trade: `python -m quantsignal trade <symbols> --broker alpaca`.
4. Automate it. Run daily before the open, so overnight news is included and
   orders fill at the open, matching the backtest:
   ```bash
   python -m quantsignal trade AAPL MSFT NVDA --broker alpaca --loop --at 09:05
   # or cron (server in New York time):
   # 5 9 * * 1-5  cd /path/to/Stock && python -m quantsignal trade AAPL MSFT NVDA --broker alpaca
   ```
5. Watch the news intraday:
   `python -m quantsignal watch AAPL MSFT NVDA --broker alpaca`. It exits
   held positions on severe negative news. Entries on strong positive events
   are opt-in (`--auto-enter`) and gated by the same skill gate and risk
   checks. Set `QS_NOTIFY_WEBHOOK_URL` (Slack/Discord) or
   `QS_TELEGRAM_BOT_TOKEN` + `QS_TELEGRAM_CHAT_ID` for alerts.
6. **Live money** takes three deliberate steps: live API keys, setting
   `QS_ENABLE_LIVE_TRADING=I_ACCEPT_THE_RISK`, then `--live` plus typing
   `LIVE` at the prompt. (The dashboard's Trade tab offers the same toggle.)

Entries are bracket orders with **GTC** time-in-force. Alpaca applies the
parent order's time-in-force to the stop and target legs, so `day` brackets
would leave positions unprotected after the first close. Alpaca cancels GTC
orders after 90 days.

### Run it 24/7 with Docker

```bash
cp .env.example .env      # add Alpaca keys, QS_SYMBOLS, optional alert webhooks
docker compose up -d --build
```

This starts three services that share one data volume (paper account,
forecast ledger, journal, caches):

- `dashboard` on http://localhost:8501
- `trader`: the daily cycle at 09:05 New York time
- `monitor`: the intraday news watch

## Finding out what really works: the Research Lab

`python -m quantsignal research SYMBOLS` (or the dashboard's **Research Lab**
tab) reruns the whole purged walk-forward validation in three ways:

- with all features
- with each feature family removed
- with each family alone

Families are technical, Fibonacci, quant math, Markov/analog sequences, HMM
regimes, market context, earnings/analysts, news, and cross-sectional ranks.

A paired moving-block bootstrap over dates gives every AUC change a 90%
confidence interval and a plain-English verdict: *adds value*, *hurts*,
*standalone signal* or *inconclusive*. Each experiment is also backtested
after costs, with the Deflated Sharpe trial count set to the number of
experiments.

Expect most families to be *inconclusive* on their own. Many encode
overlapping information, and stock returns are noisy. That is the honest
answer, and it is why the app only trades when the combined model clears the
skill gate.

## Is it working live? The track record

Every `scan`, `trade`, `analyze` and dashboard run appends its forecasts to
`~/.quantsignal/predictions.csv`. Once the forecast horizon has passed,
`python -m quantsignal scorecard` (or the **Track record** tab) grades them
against realised prices. It reports:

- hit rate, AUC, Brier score and calibration
- the return of BUY and tradable-BUY signals vs all forecasts
- the backtest's expected precision and AUC, for comparison

This is the only test no backtest can fake. Scale up only if the live
numbers hold up.

## How a decision is made

```
prices + news + earnings + analyst actions
   → causal features (~100, tested for lookahead)
   → pooled gradient-boosted trees + regularised logistic regression
   → purged walk-forward validation (out-of-sample probabilities only)
   → nested Platt calibration (each fold calibrated on earlier folds only)
   → event-driven backtest with the live rules: next-open fills, ATR
     stop/target legs (gap-aware), greedy exposure allocation,
     kill-switch, costs
   → skill gate
   → news overlay / severe-news veto, earnings blackout
   → size = conviction × vol target, capped by ¼-Kelly and max position
   → GTC bracket order (stop = 2×ATR, target = 3×ATR)
   → journal + forecast ledger
```

A symbol is **tradable** only if it passes the skill gate:

- pooled out-of-sample AUC ≥ 0.52 (mean of per-fold AUCs)
- symbol AUC ≥ 0.5
- after-cost Sharpe ≥ 0.3
- positive timing alpha against buy-and-hold
- enough trades

Every decision is logged to `~/.quantsignal/journal.csv`.

## Configuration

Every setting in `quantsignal/config.py` can be overridden with a `QS_`
environment variable or in `.env`, for example `QS_HORIZON=10`,
`QS_P_ENTER=0.57`, `QS_MAX_POSITION_PCT=0.05`, `QS_STOP_ATR_MULT=1.5`,
`QS_SENTIMENT_BACKEND=finbert`, or `QS_LM_DICTIONARY_PATH=...` (the full
[Loughran-McDonald dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/)
CSV). See `.env.example`.

## Project layout

```
quantsignal/
  data/        prices (Yahoo, Alpaca, CSV, synthetic), news (Alpaca, Yahoo, RSS), earnings, analysts
  features/    technical, fibonacci, quant, sequences (Markov/analog), regime (HMM), sentiment, events
  labeling.py  fixed-horizon and triple-barrier labels
  model.py     ensemble + purged walk-forward + Platt calibration + permutation importance
  backtest.py  event-driven simulator: next-open fills, bracket legs, live allocation rules
  research.py  Research Lab: feature-family ablations with block-bootstrap CIs
  ledger.py    forecast ledger and live scorecard
  monitor.py   intraday news monitor (exit on severe news, gated entries)
  notify.py    Slack / Discord / Telegram alerts
  metrics.py   Sharpe/Sortino/drawdown, PSR/DSR, alpha/beta, AUC/IC
  risk.py      sizing (vol target, Kelly), brackets, kill-switch
  signals.py   end-to-end engine and skill gate
  broker/      local paper broker, Alpaca REST client
  trader.py    order planning and execution, journal
  cli.py       command line
app.py         Streamlit dashboard
tests/         leakage, model honesty, backtest maths, brokers, trader rules
```

## Tests

```bash
pytest -q
```

Notable tests:

- every feature is recomputed on truncated history to prove there is **no
  lookahead**
- a **random walk is never tradable**, while a planted signal is detected
- a same-bar "perfect" signal cannot be exploited
- bracket stops and targets fill like the broker's, including gaps
- the vectorised HMM matches the textbook recursion to 1e-12 and recovers
  known regimes
- calibration is nested (no fold sees its own future)
- the Research Lab finds a planted informative family and rejects a noise one
- the news monitor exits once on severe news and never acts twice on a
  headline
- Alpaca payloads are checked against the API format (GTC brackets)
- the kill-switch blocks entries but still allows exits

GitHub Actions runs the suite and the offline demo on Python 3.11–3.13.

## Disclaimer

For research and education. Not investment advice. Trading involves risk of
loss, including more than you expect when prices gap through stops. You are
responsible for orders placed through your broker account.
