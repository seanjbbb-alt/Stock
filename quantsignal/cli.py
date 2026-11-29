"""Command-line interface.

    quantsignal scan AAPL MSFT NVDA          # rank by P(up), show tradability
    quantsignal analyze AAPL                 # full report for one symbol
    quantsignal backtest AAPL MSFT           # out-of-sample, after-cost results
    quantsignal news TSLA                    # scored headlines
    quantsignal research AAPL MSFT NVDA      # which feature families really predict?
    quantsignal scorecard                    # live track record of past forecasts
    quantsignal watch AAPL MSFT --broker alpaca            # intraday news monitor
    quantsignal trade AAPL MSFT --dry-run    # plan orders, send nothing
    quantsignal trade AAPL MSFT --broker alpaca            # Alpaca PAPER orders
    quantsignal trade AAPL MSFT --broker alpaca --loop     # every weekday 09:05 ET
    quantsignal demo                         # offline run on synthetic data
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

from .config import LIVE_TRADING_PASSPHRASE, Settings

DEFAULT_UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "XOM", "UNH", "COST"]


def _symbols(args) -> list[str]:
    if getattr(args, "symbols", None):
        return args.symbols
    env = os.environ.get("QS_SYMBOLS", "")
    picked = [x.strip().upper() for x in env.replace(";", ",").split(",") if x.strip()]
    return picked or DEFAULT_UNIVERSE


def _pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:+.2%}"


def _num(x, d=2) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{d}f}"


def _progress(frac: float, msg: str) -> None:
    sys.stderr.write(f"\r[{frac:5.0%}] {msg:<40}")
    sys.stderr.flush()
    if frac >= 1:
        sys.stderr.write("\n")


def _settings(args) -> Settings:
    over = {}
    if getattr(args, "source", None):
        over["data_source"] = args.source
    if getattr(args, "horizon", None):
        over["horizon"] = args.horizon
    if getattr(args, "broker", None):
        over["broker"] = args.broker
    if getattr(args, "start", None):
        over["start"] = args.start
    return Settings.from_env(**over)


def _run(settings: Settings, symbols: list[str], importance: bool = False):
    from .ledger import record
    from .signals import SignalEngine
    uni = SignalEngine(settings).run(symbols, progress=_progress, importance=importance)
    for sym, err in uni.errors.items():
        print(f"  ! {sym}: {err}", file=sys.stderr)
    record(uni, settings)  # every forecast goes into the live track record
    return uni


def _print_model(uni) -> None:
    m = uni.wf.metrics
    print(f"\nModel (pooled, out-of-sample, {len(uni.wf.folds)} walk-forward folds, "
          f"{uni.n_features} features, news mode: {uni.sentiment_mode})")
    print(f"  AUC {_num(m.get('auc_folds'), 3)} (mean of folds)  accuracy {_num(m.get('accuracy'), 3)}  "
          f"calibration error {_num(m.get('ece'), 3)}  "
          f"IC {_num(m.get('ic'), 3)}  precision@P≥0.55 {_num(m.get('precision_at_55'), 3)} "
          f"(base rate {_num(m.get('base_rate'), 3)}, n={m.get('n')})")
    ev = getattr(uni, "evidence", None) or {}
    if ev:
        lo, hi = ev.get("auc_ci", (float("nan"), float("nan")))
        verdict = "PROVEN EDGE" if ev.get("ok") else "NO PROVEN EDGE — the app will not open positions"
        print(f"  Evidence: AUC 90% CI {_num(lo, 3)}–{_num(hi, 3)}, portfolio alpha {_pct(ev.get('alpha_ann'))}/yr "
              f"(t = {_num(ev.get('alpha_t'))})  →  {verdict}")


def _print_bt(name: str, m: dict, b: dict) -> None:
    print(f"  {name:<10} CAGR {_pct(m['cagr'])}  Sharpe {_num(m['sharpe'])}  MaxDD {_pct(m['max_drawdown'])}  "
          f"trades {m.get('n_trades', 0)}  hit {_num(m.get('hit_rate'), 2)}  "
          f"alpha {_pct(m.get('alpha_ann'))}/yr (t={_num(m.get('alpha_t'))})  "
          f"PSR {_num(m.get('psr'), 2)}  | buy&hold CAGR {_pct(b['cagr'])} Sharpe {_num(b['sharpe'])}")


def cmd_scan(args) -> int:
    s = _settings(args)
    uni = _run(s, _symbols(args))
    if not uni.analyses:
        print("No symbols could be analysed.")
        return 1
    _print_model(uni)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n" + uni.table().to_string(index=False))
    for a in uni.analyses.values():
        if a.reasons:
            print(f"  {a.symbol}: " + " | ".join(a.reasons))
    print("\nP(up) = probability the close is higher in", s.horizon, "trading days. "
          "'tradable' requires a proven out-of-sample edge after costs.")
    return 0


def cmd_analyze(args) -> int:
    s = _settings(args)
    uni = _run(s, [args.symbol] + (args.peers or []), importance=True)
    a = uni.analyses.get(args.symbol.upper())
    if a is None:
        print("Analysis failed.")
        return 1
    _print_model(uni)
    print(f"\n{a.symbol}  {a.last_date.date()}  close {a.last_close:.2f}  ATR {a.atr:.2f}  vol {a.ann_vol:.0%}")
    print(f"  P(up {s.horizon}d): model {a.prob_model:.3f} → final {a.prob_final:.3f}   signal: {a.recommendation}"
          f"   tradable: {a.tradable}   size: {a.target_size:.2f} of sleeve")
    for r in a.reasons:
        print("  •", r)
    print("\n  Top drivers (log-odds contribution, linear component):")
    for d in a.drivers:
        print(f"    {d['feature']:<22} value {d['value']:>9.4f}   {d['contribution']:+.3f}")
    fib = a.fib
    trend = "up-swing" if fib["uptrend"] else "down-swing"
    print(f"\n  Fibonacci ({fib['lookback']}d {trend}: low {fib['swing_low']:.2f} → high {fib['swing_high']:.2f})")
    print("    " + "  ".join(f"{k*100:.1f}%={v:.2f}" for k, v in fib["retracements"].items()))
    if a.backtest:
        print("\n  Out-of-sample backtest (after costs, next-open fills):")
        _print_bt(a.symbol, a.backtest.metrics, a.backtest.benchmark_metrics)
    if uni.wf.importance is not None and len(uni.wf.importance):
        print("\n  Permutation importance (AUC drop, last fold):")
        for k, v in uni.wf.importance.head(10).items():
            print(f"    {k:<24} {v:+.4f}")
    if a.news:
        print("\n  Recent news:")
        for n in a.news[:8]:
            print(f"    {n.published:%Y-%m-%d %H:%M}  {n.score:+.2f}  {n.headline[:100]}")
    return 0


def cmd_backtest(args) -> int:
    s = _settings(args)
    uni = _run(s, _symbols(args))
    if not uni.analyses:
        return 1
    _print_model(uni)
    print("\nOut-of-sample backtests (after costs):")
    for a in uni.analyses.values():
        if a.backtest:
            _print_bt(a.symbol, a.backtest.metrics, a.backtest.benchmark_metrics)
    if uni.portfolio:
        print()
        _print_bt("PORTFOLIO", uni.portfolio.metrics, uni.portfolio.benchmark_metrics)
        print(f"  avg gross exposure {uni.portfolio.metrics.get('avg_exposure', 0):.0%}; "
              f"Deflated Sharpe (n_trials={s.n_trials}): {_num(uni.portfolio.metrics.get('dsr'), 3)}")
    return 0


def cmd_news(args) -> int:
    from .data.news import get_news
    from .features.sentiment import make_scorer
    s = _settings(args)
    items = make_scorer(s.sentiment_backend, s.lm_dictionary_path).score_items(get_news(args.symbol, s))
    if not items:
        print("No news found (Yahoo/RSS unreachable or no Alpaca keys).")
        return 1
    for n in items[: args.limit]:
        tags = f" [{', '.join(n.tags)}]" if n.tags else ""
        print(f"{n.published:%Y-%m-%d %H:%M}  {n.score:+.2f}  {n.headline[:110]}{tags}")
    print(f"\nMean sentiment: {sum(n.score for n in items) / len(items):+.3f} over {len(items)} items")
    return 0


def _make_trader(s: Settings, live: bool):
    from .broker import make_broker
    from .data import get_prices
    from .trader import Trader
    cache: dict[str, float] = {}

    def price(sym: str) -> float:
        if sym not in cache:
            cache[sym] = float(get_prices(sym, s)["close"].iloc[-1])
        return cache[sym]

    broker = make_broker(s, live=live, price_fn=price)
    return Trader(s, broker), cache


def _trade_once(s: Settings, symbols: list[str], live: bool, dry_run: bool) -> int:
    trader, cache = _make_trader(s, live)
    mode = "LIVE" if live else ("paper" if trader.broker.paper else "?")
    print(f"Broker: {trader.broker.name} ({mode}){'  [DRY RUN]' if dry_run else ''}")
    report = trader.run_cycle(symbols, dry_run=dry_run, progress=_progress)
    for a in report.universe.analyses.values():
        cache[a.symbol] = a.last_close
    print(f"Equity ${report.equity:,.2f}" + ("" if report.account_ok else "  — " + "; ".join(report.account_reasons)))
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(report.table().to_string(index=False))
    sent = [o for o in report.orders if o.result and o.result.status != "dry-run"]
    for o in sent:
        print(f"  → {o.action} {o.symbol}: {o.result.status} {o.result.message}")
    from .notify import Notifier
    notifier = Notifier(s, console=False)
    if sent and notifier.channels:
        lines = [f"{o.action} {o.symbol} qty {o.qty:g} @ ~{o.price:.2f} → {o.result.status}" for o in sent]
        notifier.send(f"QuantSignal: {len(sent)} order(s) ({mode})", "\n".join(lines), "trade")
    if not report.account_ok and notifier.channels:
        notifier.send("QuantSignal: entries blocked", "; ".join(report.account_reasons), "warning")
    return 0


def cmd_trade(args) -> int:
    s = _settings(args)
    symbols = _symbols(args)
    if args.live:
        if not s.live_trading_unlocked:
            print(f"Live trading is locked. Set QS_ENABLE_LIVE_TRADING={LIVE_TRADING_PASSPHRASE} "
                  "and use LIVE Alpaca keys. Start with paper trading first.")
            return 2
        if not args.yes:
            ans = input("REAL MONEY ORDERS. Type LIVE to continue: ")
            if ans.strip() != "LIVE":
                print("Aborted.")
                return 2
    if not args.loop:
        return _trade_once(s, symbols, args.live, args.dry_run)
    # ---- scheduler: run once per weekday at --at (New York time)
    hh, mm = (int(x) for x in args.at.split(":"))
    print(f"Scheduler: running every weekday at {args.at} America/New_York. Ctrl+C to stop.")
    last_run = None
    while True:
        now = pd.Timestamp.now(tz="America/New_York")
        due = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if now.weekday() < 5 and now >= due and last_run != now.date():
            try:
                _trade_once(s, symbols, args.live, args.dry_run)
            except Exception as exc:  # keep the loop alive
                print(f"cycle failed: {exc}", file=sys.stderr)
            last_run = now.date()
        time.sleep(30)


def cmd_watch(args) -> int:
    from .monitor import NewsMonitor
    s = _settings(args)
    symbols = _symbols(args)
    trader, _ = _make_trader(s, live=args.live)
    mon = NewsMonitor(s, trader.broker, auto_exit=not args.no_auto_exit, auto_enter=args.auto_enter)
    print(f"News monitor: {len(symbols)} symbols + open positions, every {args.interval}s during market hours. "
          f"auto-exit={'on' if mon.auto_exit else 'off'}, auto-enter={'on' if mon.auto_enter else 'off'}, "
          f"alerts → {', '.join(mon.notifier.channels) or 'console only'}. Ctrl+C to stop.")

    def show(events):
        for e in events:
            print(f"{e.time:%H:%M:%S} {e.kind:<5} {e.symbol:<6} {e.score:+.2f}  {e.headline[:90]}  {e.detail}")

    if args.once:
        mon.refresh(symbols)
        show(mon.poll_once(symbols))
        return 0
    mon.run(symbols, interval=args.interval, market_hours_only=not args.always, on_events=show)
    return 0


def cmd_scorecard(args) -> int:
    from .data import get_prices
    from .ledger import score
    s = _settings(args)
    sc = score(s, lambda sym: get_prices(sym, s))
    m = sc.metrics
    print(f"Live track record — {m.get('n', 0)} graded forecast(s), {len(sc.pending)} pending")
    if m.get("n", 0):
        print(f"  hit rate {_num(m.get('hit_rate'), 3)}   AUC {_num(m.get('auc'), 3)}   "
              f"Brier {_num(m.get('brier'), 4)}   calibration error {_num(m.get('ece'), 3)}")
        print(f"  BUY signals: {m['buy_signals']}  hit rate {_num(m.get('buy_hit_rate'), 3)}  "
              f"avg {s.horizon}d return {_pct(m.get('buy_avg_return'))}  vs all forecasts {_pct(m.get('all_avg_return'))}")
        print(f"  tradable BUYs: {m['tradable_buy_signals']}  avg return {_pct(m.get('tradable_buy_avg_return'))}")
        print(f"  backtest expected: precision@0.55 {_num(m.get('backtest_precision'), 3)}, "
              f"AUC {_num(m.get('backtest_auc'), 3)}")
        with pd.option_context("display.width", 200):
            print("\n" + sc.per_symbol.to_string(index=False, float_format="{:.3f}".format))
    for n in sc.notes:
        print("  •", n)
    return 0


def cmd_research(args) -> int:
    from .research import run_research
    from .signals import SignalEngine
    s = _settings(args)
    symbols = _symbols(args)
    eng = SignalEngine(s)
    prep = eng.prepare(symbols, progress=lambda f, m: _progress(0.15 * f, m))
    for sym, err in prep.errors.items():
        print(f"  ! {sym}: {err}", file=sys.stderr)
    if prep.ds is None:
        print("No symbols could be loaded.")
        return 1
    res = run_research(prep.ds, prep.prices, s, include_only=not args.quick, n_boot=args.boot,
                       progress=lambda f, m: _progress(0.15 + 0.85 * f, m[:38]))
    print(f"\nResearch Lab — {len(res.symbols)} symbols, {res.n_trials} experiments "
          f"(Deflated Sharpe uses n_trials={res.n_trials}), horizon {s.horizon}d")
    show = res.table[["experiment", "n_features", "auc", "delta_auc", "ci_low", "ci_high", "verdict",
                      "sharpe", "alpha_ann", "dsr"]].copy()
    with pd.option_context("display.width", 220, "display.max_colwidth", 40, "display.float_format", "{:.3f}".format):
        print(show.to_string(index=False))
    print("\nRead it as: 'Without X' rows whose 90% CI is entirely below 0 mean family X adds information;"
          "\n'Only X' rows whose CI is above 0 have standalone predictive power. Everything else is noise"
          "\nat this sample size — treat it as unproven, whatever its point estimate.")
    out = s.ensure_cache_dir() / "research"
    out.mkdir(exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    res.table.to_csv(out / f"research-{stamp}.csv", index=False)
    print(f"Saved: {out / f'research-{stamp}.csv'}")
    return 0


def cmd_demo(args) -> int:
    s = Settings.from_env(data_source="synthetic", broker="local")
    s.cache_dir = s.cache_dir / "demo"
    symbols = ["DEMO1", "DEMO2", "DEMO3", "DEMO4", "DEMO5"]
    print("OFFLINE DEMO on synthetic prices with a planted momentum signal (not real market data).")
    trader, cache = _make_trader(s, live=False)
    report = trader.run_cycle(symbols, dry_run=False, progress=_progress)
    uni = report.universe
    _print_model(uni)
    with pd.option_context("display.width", 200):
        print("\n" + uni.table().to_string(index=False))
    if uni.portfolio:
        print("\nOut-of-sample portfolio backtest (after costs):")
        _print_bt("PORTFOLIO", uni.portfolio.metrics, uni.portfolio.benchmark_metrics)
    print(f"\nLocal paper account (state: {s.cache_dir / 'paper_account.json'}) — equity ${report.equity:,.2f}")
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(report.table().to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="quantsignal", description="Research-driven stock direction signals and trading.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--source", choices=["auto", "yahoo", "alpaca", "csv", "synthetic"])
    common.add_argument("--horizon", type=int, help="forecast horizon in trading days (default 5)")
    common.add_argument("--start", help="history start date, e.g. 2012-01-01")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("scan", parents=[common], help="rank symbols by P(up)")
    sp.add_argument("symbols", nargs="*")
    sp.set_defaults(func=cmd_scan)

    sp = sub.add_parser("analyze", parents=[common], help="detailed report for one symbol")
    sp.add_argument("symbol")
    sp.add_argument("--peers", nargs="*", help="extra symbols to pool for training")
    sp.set_defaults(func=cmd_analyze)

    sp = sub.add_parser("backtest", parents=[common], help="out-of-sample backtest")
    sp.add_argument("symbols", nargs="*")
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("news", parents=[common], help="scored headlines")
    sp.add_argument("symbol")
    sp.add_argument("--limit", type=int, default=20)
    sp.set_defaults(func=cmd_news)

    sp = sub.add_parser("trade", parents=[common], help="plan and place orders")
    sp.add_argument("symbols", nargs="*")
    sp.add_argument("--broker", choices=["local", "alpaca"])
    sp.add_argument("--dry-run", action="store_true", help="plan orders but send nothing")
    sp.add_argument("--live", action="store_true", help="REAL MONEY (Alpaca live; extra unlock required)")
    sp.add_argument("--yes", action="store_true", help="skip the interactive live confirmation")
    sp.add_argument("--loop", action="store_true", help="run every weekday at --at")
    sp.add_argument("--at", default="09:05", help="New York time for --loop (default 09:05, pre-open)")
    sp.set_defaults(func=cmd_trade)

    sp = sub.add_parser("watch", parents=[common], help="real-time news monitor (exits on severe news)")
    sp.add_argument("symbols", nargs="*")
    sp.add_argument("--broker", choices=["local", "alpaca"])
    sp.add_argument("--interval", type=int, default=120, help="seconds between polls (default 120)")
    sp.add_argument("--auto-enter", action="store_true", help="buy on strong positive events (gated)")
    sp.add_argument("--no-auto-exit", action="store_true", help="alert only on severe news; don't sell")
    sp.add_argument("--live", action="store_true", help="REAL MONEY (needs the live unlock)")
    sp.add_argument("--always", action="store_true", help="poll outside market hours too")
    sp.add_argument("--once", action="store_true", help="single poll, then exit")
    sp.set_defaults(func=cmd_watch)

    sp = sub.add_parser("scorecard", parents=[common], help="grade past forecasts against what happened")
    sp.set_defaults(func=cmd_scorecard)

    sp = sub.add_parser("research", parents=[common], help="which feature families really predict?")
    sp.add_argument("symbols", nargs="*")
    sp.add_argument("--quick", action="store_true", help="leave-one-family-out only (half the runs)")
    sp.add_argument("--boot", type=int, default=300, help="bootstrap resamples (default 300)")
    sp.set_defaults(func=cmd_research)

    sp = sub.add_parser("demo", help="offline demo on synthetic data")
    sp.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
