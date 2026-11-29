import pandas as pd
import pytest

from quantsignal.data.news import NewsItem, dedupe, parse_rss, parse_yfinance_news
from quantsignal.features.sentiment import LexiconScorer, daily_sentiment, session_dates

scorer = LexiconScorer()


@pytest.mark.parametrize("text,sign", [
    ("Apple beats Wall Street estimates, raises guidance on strong iPhone demand", 1),
    ("Nvidia shares surge to record high after blowout quarter", 1),
    ("Tesla misses estimates and cuts outlook as margins weaken", -1),
    ("SEC opens investigation into company's accounting", -1),
    ("Retailer files for Chapter 11 bankruptcy protection", -1),
    ("Analyst upgrades stock to buy, lifts price target", 1),
])
def test_lexicon_direction(text, sign):
    score, _ = scorer.score_text(text)
    assert score * sign > 0.2


def test_negation_flips_positive():
    pos, _ = scorer.score_text("results were strong")
    neg, _ = scorer.score_text("results were not strong")
    assert pos > 0 > neg


def test_raises_concerns_is_negative():
    score, tags = scorer.score_text("Report raises concerns over outlook")
    assert score < 0 and "concern" in tags and "guidance_up" not in tags


def test_finance_neutral_words_are_neutral():
    score, _ = scorer.score_text("Company reports tax liability and cost of revenue")
    assert score == 0


def test_severe_tags():
    items = scorer.score_items([NewsItem(pd.Timestamp("2024-03-01 15:00", tz="UTC"),
                                         "Company files for bankruptcy")])
    assert "bankruptcy" in items[0].tags and items[0].score < -0.6


def test_after_close_news_moves_to_next_session():
    idx = pd.bdate_range("2024-03-04", periods=5)  # Mon..Fri
    items = [
        NewsItem(pd.Timestamp("2024-03-04 14:00", tz="UTC"), "a"),  # 09:00 NY Monday → Monday
        NewsItem(pd.Timestamp("2024-03-04 21:30", tz="UTC"), "b"),  # 16:30 NY Monday → Tuesday
        NewsItem(pd.Timestamp("2024-03-09 15:00", tz="UTC"), "c"),  # Saturday → after index
    ]
    pos = session_dates(items, idx)
    assert pos.tolist() == [0, 1, -1]


def test_daily_sentiment_decays_and_starts_with_coverage():
    idx = pd.bdate_range("2024-03-04", periods=10)
    items = scorer.score_items([NewsItem(pd.Timestamp("2024-03-06 14:00", tz="UTC"),
                                         "Company beats estimates and raises guidance")])
    d = daily_sentiment(items, idx)
    assert d["sent_decay"].iloc[:2].isna().all()  # before first headline: no coverage
    s = d["sent_decay"].iloc[2:]
    assert s.iloc[0] > 0 and s.is_monotonic_decreasing
    assert d["news_count"].iloc[2] == 1


def test_parse_yfinance_both_formats():
    new = [{"content": {"title": "Stock rallies", "pubDate": "2024-05-01T13:00:00Z",
                        "provider": {"displayName": "Reuters"}, "canonicalUrl": {"url": "u"}}}]
    old = [{"title": "Old headline", "providerPublishTime": 1714568400, "publisher": "AP", "link": "l"}]
    a, b = parse_yfinance_news(new, "X"), parse_yfinance_news(old, "X")
    assert a[0].headline == "Stock rallies" and a[0].source == "Reuters"
    assert b[0].published == pd.Timestamp("2024-05-01 13:00", tz="UTC")


def test_parse_rss_and_dedupe():
    xml = """<rss><channel>
      <item><title>Shares jump</title><pubDate>Wed, 01 May 2024 13:00:00 +0000</pubDate><link>x</link></item>
      <item><title>Shares jump!</title><pubDate>Wed, 01 May 2024 12:00:00 +0000</pubDate></item>
    </channel></rss>"""
    items = parse_rss(xml, "X")
    assert len(items) == 2 and len(dedupe(items)) == 1


def test_alpaca_news_history_is_cached_incrementally(tmp_path, monkeypatch):
    from quantsignal.config import Settings
    from quantsignal.data import news as news_mod
    calls = []

    def fake_fetch(symbol, settings, start=None, end=None, **kw):
        calls.append(start)
        if len(calls) == 1:
            return [NewsItem(pd.Timestamp("2024-01-02 15:00", tz="UTC"), "Old headline")]
        return [NewsItem(pd.Timestamp("2024-02-01 15:00", tz="UTC"), "New headline")]

    monkeypatch.setattr(news_mod, "fetch_alpaca_news", fake_fetch)
    s = Settings(cache_dir=tmp_path, alpaca_key_id="k", alpaca_secret_key="s", data_source="auto")
    first = news_mod.cached_alpaca_history("XYZ", s, "2020-01-01")
    second = news_mod.cached_alpaca_history("XYZ", s, "2020-01-01")
    assert [n.headline for n in first] == ["Old headline"]
    assert {n.headline for n in second} == {"Old headline", "New headline"}
    assert calls == ["2020-01-01", "2024-01-01"]  # second call only fetches since the newest cached item


@pytest.mark.parametrize("text,sign,tag", [
    ("OpenAI Countersues Apple, Saying It Pushed Suppliers to Shun Its Devices", -1, None),
    ("Apple's COO Has Now Filed to Sell $39 Million of Stock in 3 Days", -1, "insider_selling"),
    ("Nvidia CEO buys $2 million of shares", 1, "insider_buying"),
    ("Company announces $10 billion share buyback", 1, "buyback"),
])
def test_real_world_headline_patterns(text, sign, tag):
    score, tags = scorer.score_text(text)
    assert score * sign > 0.2
    if tag:
        assert tag in tags


def test_yahoo_ticker_order_sets_relevance():
    raw = [{"content": {"title": "Qualcomm and Nvidia soar as chips rebound", "pubDate": "2024-05-01T13:00:00Z",
                        "finance": {"stockTickers": [{"symbol": "QCOM"}, {"symbol": "NVDA"}, {"symbol": "AAPL"}]}}},
           {"content": {"title": "Apple unveils new iPhone", "pubDate": "2024-05-01T14:00:00Z",
                        "finance": {"stockTickers": [{"symbol": "AAPL"}]}}},
           {"content": {"title": "Markets wrap", "pubDate": "2024-05-01T15:00:00Z"}}]
    items = parse_yfinance_news(raw, "AAPL")
    assert [round(i.relevance, 3) for i in items] == [0.333, 1.0, 1.0]
    assert items[0].symbols == ("QCOM", "NVDA", "AAPL")


def test_relevance_weighting_and_veto_scope():
    from quantsignal.data.news import relevance_for
    assert relevance_for("AAPL", ["AAPL", "MSFT"], ordered=False) == 1.0
    assert relevance_for("AAPL", list("ABCDEFGH") + ["AAPL"], ordered=False) == pytest.approx(2 / 9)
    assert relevance_for("AAPL", ["MSFT"], ordered=True) == 0.5
    idx = pd.bdate_range("2024-03-04", periods=3)
    on_topic = NewsItem(pd.Timestamp("2024-03-04 14:00", tz="UTC"), "Company beats estimates", relevance=1.0)
    off_topic = NewsItem(pd.Timestamp("2024-03-04 15:00", tz="UTC"), "Rival files for bankruptcy", relevance=0.25)
    scorer.score_items([on_topic, off_topic])
    d = daily_sentiment([on_topic, off_topic], idx)
    expected = (on_topic.score * 1.0 + off_topic.score * 0.25) / 1.25
    assert d["sent_mean"].iloc[0] == pytest.approx(expected)
    assert d["news_severe"].iloc[0] == 0  # off-topic bankruptcy is not this stock's severe event
