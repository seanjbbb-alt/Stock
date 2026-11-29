import json

import pandas as pd
import pytest

from quantsignal.broker import LocalPaperBroker, OrderRequest
from quantsignal.config import Settings
from quantsignal.data.news import NewsItem
from quantsignal.monitor import NewsMonitor
from quantsignal.notify import Notifier
from tests.test_brokers_trader import _analysis, _universe

NOW = pd.Timestamp("2024-06-05 15:00", tz="UTC")  # 11:00 New York


class Recorder:
    def __init__(self):
        self.calls = []

    def send(self, title, body="", level="info"):
        self.calls.append((level, title, body))
        return {}

    channels = []


class Engine:
    def __init__(self, uni):
        self.uni = uni

    def run(self, symbols, **kw):
        return self.uni


def _monitor(tmp_path, news, held=("HELD",), auto_enter=False, uni=None):
    s = Settings(cache_dir=tmp_path, slippage_bps=0, cost_bps=0)
    broker = LocalPaperBroker(tmp_path / "a.json", lambda x: 50.0, 100_000, 0, 0)
    for sym in held:
        broker.submit_order(OrderRequest(sym, "buy", qty=10))
    uni = uni or _universe(_analysis("GOOD", 0.54, close=50.0), _analysis("HELD", 0.6, close=50.0))
    rec = Recorder()
    mon = NewsMonitor(s, broker, engine=Engine(uni), notifier=rec, auto_enter=auto_enter,
                      news_fn=lambda sym, since: news.get(sym, []), now_fn=lambda: NOW)
    mon.refresh(["GOOD", "HELD"])
    return mon, broker, rec


def test_severe_news_exits_held_position_once(tmp_path):
    bad = NewsItem(NOW - pd.Timedelta(minutes=5), "SEC opens fraud investigation into company")
    mon, broker, rec = _monitor(tmp_path, {"HELD": [bad]})
    events = mon.poll_once(["GOOD", "HELD"])
    assert [e.kind for e in events] == ["EXIT"] and events[0].ok
    assert "HELD" not in broker.get_positions()
    assert rec.calls[0][0] == "critical"
    assert mon.poll_once(["GOOD", "HELD"]) == []  # same headline is never acted on twice
    seen = json.loads((tmp_path / "monitor_seen.json").read_text())
    assert any("fraud" in k for k in seen)


def test_positive_event_alerts_without_auto_enter_and_buys_with_it(tmp_path):
    good = NewsItem(NOW - pd.Timedelta(minutes=2), "Company beats estimates and raises full-year guidance")
    mon, broker, rec = _monitor(tmp_path, {"GOOD": [good]}, held=())
    ev = mon.poll_once(["GOOD"])[0]
    assert ev.kind == "ALERT" and "would buy" in ev.detail and "GOOD" not in broker.get_positions()

    mon2, broker2, _ = _monitor(tmp_path / "b", {"GOOD": [good]}, held=(), auto_enter=True)
    ev2 = mon2.poll_once(["GOOD"])[0]
    assert ev2.kind == "ENTER" and ev2.ok
    assert "GOOD" in broker2.get_positions()  # P(up) 0.54 + strong positive news crossed 0.55


def test_positive_event_respects_skill_gate(tmp_path):
    good = NewsItem(NOW - pd.Timedelta(minutes=2), "Company beats estimates and raises guidance")
    weak = _analysis("GOOD", 0.6, tradable=False, close=50.0)
    weak.skill_ok = False
    mon, broker, _ = _monitor(tmp_path, {"GOOD": [good]}, held=(), auto_enter=True, uni=_universe(weak))
    ev = mon.poll_once(["GOOD"])[0]
    assert ev.kind == "ALERT" and "skill gate" in ev.detail and broker.get_positions() == {}


def test_old_news_is_ignored(tmp_path):
    old = NewsItem(NOW - pd.Timedelta(days=3), "SEC opens fraud investigation into company")
    mon, broker, _ = _monitor(tmp_path, {"HELD": [old]})
    assert mon.poll_once(["HELD"]) == [] and "HELD" in broker.get_positions()


class FakeResp:
    status_code = 200


class FakeSession:
    def __init__(self):
        self.posts = []

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        return FakeResp()


@pytest.mark.parametrize("url,key", [("https://hooks.slack.com/services/x", "text"),
                                     ("https://discord.com/api/webhooks/1/abc", "content")])
def test_notifier_webhook_formats(url, key):
    sess = FakeSession()
    n = Notifier(Settings(notify_webhook_url=url), session=sess, console=False)
    assert n.send("Title", "body", "trade") == {"webhook": True}
    assert set(sess.posts[0][1]) == {key} and "Title" in sess.posts[0][1][key]


def test_notifier_telegram():
    sess = FakeSession()
    n = Notifier(Settings(telegram_bot_token="T", telegram_chat_id="42"), session=sess, console=False)
    n.send("Hello")
    url, payload = sess.posts[0]
    assert url == "https://api.telegram.org/botT/sendMessage" and payload["chat_id"] == "42"
