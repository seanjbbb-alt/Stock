# Getting started (no programming needed)

QuantSignal runs on your own computer and opens in your web browser. Your
keys and data stay on your machine.

## 1. Download

1. Open https://github.com/seanjbbb-alt/Stock.
2. Click the green **Code** button.
3. Choose **Download ZIP**.
4. Unzip it anywhere, for example your Documents folder.

## 2. Install Python (one time)

Download Python 3.12 from https://www.python.org/downloads/ and install it.

- **Windows:** tick **"Add python.exe to PATH"** on the first installer
  screen.
- **Mac:** run the installer, then also run *Install Certificates* from the
  Python folder in Applications.

## 3. Start the app

| Your computer | What to do |
|---|---|
| Windows | Double-click **`start.bat`** |
| Mac | Double-click **`start.command`** (the first time: right-click → *Open* → *Open*) |
| Linux | Run `./start.sh` in a terminal |

The first start installs everything, which takes a few minutes. Later starts
take seconds. Your browser opens at **http://localhost:8501**. Keep the black
window open while you use the app.

## 4. Get a forecast

1. In the left sidebar, type the stocks you care about (more stocks give the
   model more to learn from; 10–30 is good).
2. Click **Run analysis**. With 10 stocks it takes about a minute.
3. Read the tabs:
   - **Scanner:** each stock's probability of being higher in 5 trading days,
     and whether it is **tradable**.
   - **Symbol:** chart with Fibonacci levels, the reasons behind the forecast,
     and analyst history.
   - **Backtest:** how these exact rules would have done on data the model
     never saw, after costs, compared with simply holding the stocks.
   - **Research Lab:** which kinds of signals actually work for your stocks.
   - **Track record:** how past forecasts turned out in real life.
   - **News:** headlines with their sentiment scores.

**"NO PROVEN EDGE" is an answer, not an error.** It means that, tested on
history it had not seen, the model did not beat simply holding the stock
after costs. In that case the app will not trade the stock, and neither
should you based on this app.

## 5. Practise with fake money (paper trading)

1. Create a free account at https://alpaca.markets.
2. Open **Paper Trading → API Keys** and generate keys.
3. In the app's sidebar, open **🔑 Connect your accounts**, paste both keys,
   keep **Paper trading** ticked, and click **Save**.
4. Set **Broker** to **alpaca**.
5. In the **Trade** tab, click **Plan orders**, review them, tick the box,
   and click **Send orders**.

Each order has an automatic stop-loss and take-profit at the broker. The
Alpaca keys also give the model years of news history to learn from.

## 6. Let it run by itself (optional)

The app only trades when something runs it each morning. Use either option
on a computer that stays on:

- **Simple:** open a terminal in the folder and run
  `.venv/bin/quantsignal trade --broker alpaca --loop`
  (on Windows: `.venv\Scripts\quantsignal trade --broker alpaca --loop`).
  It places the day's orders before the market opens. Add the news watcher
  in a second terminal with `... quantsignal watch --broker alpaca`.
- **Server:** with Docker installed, run `docker compose up -d`. It starts
  the dashboard, the daily trader and the news watcher, and restarts them
  automatically.

Set `QS_SYMBOLS` in the `.env` file to choose which stocks the automatic
runs use.

## 7. Get alerts on your phone (optional)

In **🔑 Connect your accounts**, add either:

- a Slack or Discord webhook URL, or
- a Telegram bot token and chat id.

You'll be notified when orders are placed or important news hits a stock you
own.

## 8. Put the dashboard online (optional, free)

1. Sign in at https://share.streamlit.io with GitHub.
2. Choose **Create app** and pick this repository, the branch, and `app.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   APCA_API_KEY_ID = "your key id"
   APCA_API_SECRET_KEY = "your secret"
   APCA_API_BASE_URL = "https://paper-api.alpaca.markets"
   ```
4. Click **Deploy**.

A hosted dashboard sleeps when nobody uses it, so automatic daily trading
still needs step 6.

## Real money

Only after weeks of paper trading where the **Track record** tab confirms the
forecasts hold up. Live trading is deliberately locked. You need all three:

- live Alpaca keys,
- `QS_ENABLE_LIVE_TRADING=I_ACCEPT_THE_RISK` in `.env`,
- the `--live` flag (or the dashboard toggle) plus typing `LIVE` to confirm.

No software can guarantee profits. Only risk money you can afford to lose.
