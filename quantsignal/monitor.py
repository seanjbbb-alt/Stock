"""Real-time news monitor.

Runs during market hours and polls fresh headlines for watched symbols and
everything you hold, then reacts within minutes:

- **Severe negative news on a held position → exit now.** Stocks with bad
  news keep drifting down for weeks to months, unlike large moves without
  news, which tend to reverse (Chan 2003, JFE). Severe means a bankruptcy,
  fraud/SEC probe, guidance cut, dividend cut, delisting, halt, or
  regulatory rejection tag *and* strongly negative tone.
- **Strong positive event → consider an entry**, only if the symbol already
  passed the skill gate this morning and the news-adjusted P(up) clears
  ``p_enter``. Orders go through the same sizing and risk checks as the
  daily cycle. Off unless ``--auto-enter``; otherwise you get an alert.
- **Other notable headlines → alert.**

Honest caveat: professional traders price headlines within seconds to
minutes (Busse & Green 2002, JFE), so a polling bot will rarely catch the
initial jump. Its edge is risk control and the documented multi-day drift,
not speed.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace

import pandas as pd

from .broker import Broker
from .config import Settings
from .data.news import NewsItem, latest_news
from .features.sentiment import SEVERE_TAGS, make_scorer
from .notify import Notifier
from .risk import position_size
from .signals import SignalEngine, UniverseAnalysis, logit, sigmoid
from .trader import CycleReport, PlannedOrder, Trader

POSITIVE_EVENTS = {"earnings_beat", "guidance_up", "approval", "pt_raise", "analyst_upgrade", "record",
                   "buyback", "dividend_up"}


@dataclass
class MonitorEvent:
    time: pd.Timestamp
    symbol: str
    kind: str  # EXIT | ENTER | ALERT | KILL
    headline: str
    score: float
    tags: tuple
    detail: str = ""
    ok: bool | None = None


class NewsMonitor:
    def __init__(self, settings: Settings, broker: Broker, engine: SignalEngine | None = None,
                 notifier: Notifier | None = None, news_fn=None, auto_exit: bool = True,
                 auto_enter: bool = False, now_fn=None):
        self.s = settings
        self.broker = broker
        self.engine = engine or SignalEngine(settings)
        self.notifier = notifier or Notifier(settings)
        self.news_fn = news_fn or (lambda sym, since: latest_news(sym, settings, since))
        self.scorer = make_scorer(settings.sentiment_backend, settings.lm_dictionary_path)
        self.auto_exit, self.auto_enter = auto_exit, auto_enter
        self.now = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
        self.trader = Trader(settings, broker, self.engine)
        self.uni: UniverseAnalysis | None = None
        self.uni_date = None
        self.kill_notified = None
        self.seen_path = settings.ensure_cache_dir() / "monitor_seen.json"
        try:
            self.seen: list[str] = json.loads(self.seen_path.read_text())
        except (OSError, ValueError):
            self.seen = []
        self._seen_set = set(self.seen)

    # ------------------------------------------------------------ helpers
    def _ny_now(self) -> pd.Timestamp:
        return self.now().tz_convert("America/New_York")

    def market_open(self) -> bool:
        flag = self.broker.is_market_open()
        if flag is not None:
            return flag
        t = self._ny_now()
        return t.weekday() < 5 and (9, 30) <= (t.hour, t.minute) < (16, 0)

    def refresh(self, symbols: list[str], force: bool = False) -> None:
        """Re-run the model once per day (morning) to know what is tradable."""
        today = self._ny_now().date()
        if force or self.uni is None or self.uni_date != today:
            self.uni = self.engine.run(symbols)
            self.uni_date = today

    @staticmethod
    def _key(sym: str, it: NewsItem) -> str:
        return f"{sym}|{it.published.isoformat()}|{it.headline[:80].lower()}"

    def _mark_seen(self, key: str) -> None:
        if key not in self._seen_set:
            self._seen_set.add(key)
            self.seen.append(key)

    def _save_seen(self) -> None:
        self.seen = self.seen[-5000:]
        self._seen_set = set(self.seen)
        try:
            self.seen_path.write_text(json.dumps(self.seen))
        except OSError:
            pass

    # --------------------------------------------------------------- poll
    def poll_once(self, symbols: list[str], lookback_hours: float = 24) -> list[MonitorEvent]:
        now = self.now()
        since = now - pd.Timedelta(hours=lookback_hours)
        events: list[MonitorEvent] = []
        positions = self.broker.get_positions()
        acct = self.broker.get_account()
        chk = self.trader.risk.account_check(acct.equity, acct.last_equity, acct.trading_blocked)
        if not chk.ok and self.kill_notified != self._ny_now().date():
            self.kill_notified = self._ny_now().date()
            self.notifier.send("Kill-switch active", "; ".join(chk.reasons), "warning")
            events.append(MonitorEvent(now, "*", "KILL", "", 0.0, (), "; ".join(chk.reasons)))
        for sym in dict.fromkeys([*symbols, *positions]):
            try:
                items = self.news_fn(sym, since)
            except Exception:
                continue
            fresh = [it for it in items if it.published >= since and self._key(sym, it) not in self._seen_set]
            if not fresh:
                continue
            self.scorer.score_items(fresh)
            for it in sorted(fresh, key=lambda n: n.published):
                self._mark_seen(self._key(sym, it))
                ev = self._react(sym, it, positions, entries_allowed=chk.ok)
                if ev is not None:
                    events.append(ev)
        self._save_seen()
        return events

    def _react(self, sym: str, it: NewsItem, positions: dict, entries_allowed: bool) -> MonitorEvent | None:
        s = self.s
        score = float(it.score or 0.0)
        tags = tuple(it.tags)
        pos = positions.get(sym)
        held = pos is not None and pos.qty > 0
        rel = float(getattr(it, "relevance", 1.0))
        severe = bool(set(tags) & SEVERE_TAGS) and score <= s.news_veto_score and rel >= 0.5
        now = self.now()
        if held and severe:
            ev = MonitorEvent(now, sym, "EXIT", it.headline, score, tags)
            if self.auto_exit:
                res = self.broker.close_position(sym)
                ev.ok, ev.detail = res.ok, f"position closed: {res.status} {res.message}".strip()
                positions.pop(sym, None)
                order = PlannedOrder(sym, "SELL", float("nan"), pos.current_price, qty=pos.qty,
                                     notional=pos.market_value, reasons=[f"severe news: {it.headline[:120]}"],
                                     result=res)
                self.trader.journal(CycleReport(now, False, 0.0, [order], True, []))
            else:
                ev.detail = "auto-exit disabled — review this position now"
            self.notifier.send(f"{sym}: SEVERE NEWS — {'EXITED' if self.auto_exit else 'review position'}",
                               f"{it.headline}\nscore {score:+.2f} · {', '.join(tags)}\n{ev.detail}", "critical")
            return ev
        if not held and score >= s.monitor_entry_score and set(tags) & POSITIVE_EVENTS and rel >= 1.0:
            return self._consider_entry(sym, it, entries_allowed)
        if abs(score) >= s.monitor_alert_score and rel >= 0.5:
            self.notifier.send(f"{sym}: {'positive' if score > 0 else 'negative'} news ({score:+.2f})",
                               it.headline, "signal" if score > 0 else "warning")
            return MonitorEvent(now, sym, "ALERT", it.headline, score, tags)
        return None

    def _consider_entry(self, sym: str, it: NewsItem, entries_allowed: bool) -> MonitorEvent:
        s = self.s
        now = self.now()
        score = float(it.score or 0.0)
        ev = MonitorEvent(now, sym, "ALERT", it.headline, score, tuple(it.tags))
        a = self.uni.analyses.get(sym) if self.uni else None
        if a is None:
            ev.detail = "not in this morning's analysed universe"
        elif not a.skill_ok:
            ev.detail = "no proven edge for this symbol (skill gate)"
        elif a.days_to_earnings is not None and a.days_to_earnings <= s.earnings_blackout_days:
            ev.detail = "inside the earnings blackout"
        elif not entries_allowed:
            ev.detail = "kill-switch active"
        else:
            p_new = sigmoid(logit(a.prob_model) + s.news_overlay_weight * score)
            if p_new < s.p_enter:
                ev.detail = f"news-adjusted P(up) {p_new:.3f} still below entry {s.p_enter}"
            else:
                aw = al = None
                if a.backtest is not None and not a.backtest.trades.empty:
                    r = a.backtest.trades["return"]
                    if (r > 0).sum() >= 5 and (r < 0).sum() >= 5:
                        aw, al = float(r[r > 0].mean()), float(-r[r < 0].mean())
                size = position_size(p_new, a.ann_vol, s, avg_win=aw, avg_loss=al)
                one = replace(a, prob_final=p_new, tradable=True, target_size=size, veto=None,
                              recommendation="BUY (news)")
                orders, acct, _, _ = self.trader.plan(UniverseAnalysis({sym: one}, None, None, {}, "overlay", 0))
                order = next(o for o in orders if o.symbol == sym)
                if order.action != "BUY":
                    ev.detail = "; ".join(order.reasons) or "risk checks blocked the entry"
                else:
                    order.reasons.append(f"news: {it.headline[:120]}")
                    self.trader.execute([order], dry_run=not self.auto_enter)
                    self.trader.journal(CycleReport(now, not self.auto_enter, acct.equity, [order], True, []))
                    ev.kind = "ENTER" if self.auto_enter else "ALERT"
                    ev.ok = bool(order.result and order.result.ok)
                    verb = "BOUGHT" if self.auto_enter else "would buy (auto-enter off)"
                    ev.detail = (f"{verb} {order.qty:g} @ ~{order.price:.2f}, stop {order.stop_loss}, "
                                 f"target {order.take_profit}; P(up) {a.prob_model:.3f}→{p_new:.3f}")
        self.notifier.send(f"{sym}: positive event ({score:+.2f})", f"{it.headline}\n{ev.detail}",
                           "trade" if ev.kind == "ENTER" else "signal")
        return ev

    # ---------------------------------------------------------------- run
    def run(self, symbols: list[str], interval: int | None = None, market_hours_only: bool = True,
            max_cycles: int | None = None, on_events=None) -> None:
        interval = interval or self.s.monitor_interval_sec
        cycles = 0
        while max_cycles is None or cycles < max_cycles:
            cycles += 1
            try:
                if not market_hours_only or self.market_open():
                    self.refresh(symbols)
                    events = self.poll_once(symbols)
                    if on_events and events:
                        on_events(events)
            except Exception as exc:  # keep monitoring through transient errors
                self.notifier.send("Monitor error", str(exc)[:300], "warning")
            if max_cycles is None or cycles < max_cycles:
                time.sleep(interval)
