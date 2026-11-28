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
  nearest-neighbour analog forecasting, runs test, streaks
- **Company news:** finance-specific sentiment (Loughran-McDonald style, or
  optional FinBERT), event detection (earnings beat or miss, guidance,
  downgrades, SEC probes, bankruptcy), and a severe-news veto
- **Earnings:** post-earnings-announcement drift features and a pre-earnings
  entry blackout

It then **places orders**: bracket orders (entry + ATR stop-loss + ATR
take-profit) through **Alpaca** (paper or live) or an offline local paper
account. Risk controls include volatility targeting, fractional Kelly,
position and exposure caps, and a daily loss kill-switch.

> **Read this first.** No software can guarantee stock-market profits.
> QuantSignal is built to find *small, statistically verified* edges and to
> **refuse to trade when it can't prove one**. Every result shown is out of
> sample and after costs. Paper trade before using real money. See
> [RESEARCH.md](RESEARCH.md) for the evidence and its limits.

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
5. **Live money** takes three deliberate steps: live API keys, setting
   `QS_ENABLE_LIVE_TRADING=I_ACCEPT_THE_RISK`, then `--live` plus typing
   `LIVE` at the prompt. (The dashboard's Trade tab offers the same toggle.)

## How a decision is made

```
prices + news + earnings
   → causal features (91+, tested for lookahead)
   → pooled gradient-boosted trees + regularised logistic regression
   → purged walk-forward validation (out-of-sample probabilities only)
   → cost-aware backtest (next-open fills) → skill gate
   → news overlay / severe-news veto, earnings blackout
   → size = conviction × vol target, capped by ¼-Kelly and max position
   → bracket order (stop = 2×ATR, target = 3×ATR) → journal
```

A symbol is **tradable** only if it passes the skill gate: pooled
out-of-sample AUC ≥ 0.52, symbol AUC ≥ 0.5, after-cost Sharpe ≥ 0.3,
positive timing alpha against buy-and-hold, and enough trades. Every decision
is logged to `~/.quantsignal/journal.csv`.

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
  data/        prices (Yahoo, Alpaca, CSV, synthetic), news (Alpaca, Yahoo, RSS), earnings
  features/    technical, fibonacci, quant, sequences (Markov/analog), sentiment, events
  labeling.py  fixed-horizon and triple-barrier labels
  model.py     ensemble + purged walk-forward + permutation importance
  backtest.py  next-open execution, costs, trade stats, portfolio rules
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
- Alpaca bracket payloads are checked against the API format
- the kill-switch blocks entries but still allows exits

## Disclaimer

For research and education. Not investment advice. Trading involves risk of
loss, including more than you expect when prices gap through stops. You are
responsible for orders placed through your broker account.
