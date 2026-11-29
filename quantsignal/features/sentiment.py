"""Financial news sentiment.

Research basis:
- Tetlock (2007) and Tetlock, Saar-Tsechansky & Macskassy (2008): negative
  words in news predict lower next-day returns and lower future earnings.
- Loughran & McDonald (2011): general-purpose dictionaries misclassify
  finance words ("liability", "tax", "cost" are not negative), so use a
  finance-specific lexicon. Load the full LM Master Dictionary via
  ``QS_LM_DICTIONARY_PATH`` for best coverage.
- Araci (2019) FinBERT: a transformer fine-tuned on financial text; optional
  backend here (``QS_SENTIMENT_BACKEND=finbert``, needs ``transformers``).
- Ke, Kelly & Xiu (2019): news sentiment is priced quickly — most of the
  effect lands within ~1–2 days, so features decay fast.

Timing: a headline published after 16:00 New York time is assigned to the
next trading session, so features never use news the market hadn't seen.
"""
from __future__ import annotations

import csv
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.news import NewsItem

POSITIVE = set("""
beat beats beating exceed exceeded exceeds exceeding surpass surpassed surpasses outperform
outperformed outperforms outperforming upgrade upgraded upgrades record strong stronger strongest
growth grew grow growing gain gains gained profit profits profitable profitability rally rallies
rallied surge surged surges surging soar soared soars soaring jump jumped jumps boost boosted
boosts improve improved improves improvement improving expand expanded expands expansion optimistic
optimism bullish upbeat robust breakthrough approval approved approves win wins won award awarded
awarded partnership buyback buybacks repurchase innovative innovation efficiency success successful
opportunity opportunities favorable positive accelerate accelerated accelerating rebound rebounded
recover recovered recovery upside outpace outpaced tops topped milestone tailwind tailwinds
strength strengthen strengthened lucrative attractive advantage advantages achievement achieve
achieved resilient resilience momentum overweight
""".split())

NEGATIVE = set("""
miss missed misses missing downgrade downgraded downgrades cut cuts cutting weak weaker weakest
weakness loss losses lose losing lost decline declined declines declining drop dropped drops fall
fell falls falling plunge plunged plunges plunging tumble tumbled tumbles slump slumped slumps sink
sank sinks crash crashed crashes slide slid slides selloff bearish pessimistic pessimism warn warns
warned warning lawsuit lawsuits sue sued sues litigation investigation investigations probe probes
subpoena fraud fraudulent scandal penalty penalties fined recall recalls recalled bankruptcy
bankrupt default defaults defaulted delisted delisting layoff layoffs impairment impairments
writedown writedowns shortfall halt halted suspend suspended suspends delay delayed delays breach
breaches hack hacked outage concern concerns worry worries worried fear fears uncertainty headwind
headwinds downturn recession slowdown slowing disappoint disappointed disappointing disappoints
underperform underperformed underperforms dilution dilutive misconduct violation violations
antitrust adverse negative struggle struggles struggling fail failed fails failure resign resigns
resigned downside plummet plummeted slash slashed slashes tariff tariffs underweight deficit
volatile turmoil crisis risky jeopardize restatement restated insolvency insolvent
countersue countersues countersued countersuing countersuit countersuits accuse accuses accused
accusing accusation accusations allege alleges alleged alleging allegation allegations coerce
coerced coercing coercion threaten threatens threatened threatening infringe infringes infringed
infringement indicted indictment
""".split())

NEGATORS = {"not", "no", "never", "without", "nor", "neither", "barely", "hardly", "isn't",
            "wasn't", "aren't", "didn't", "doesn't", "don't", "won't", "cannot", "can't", "fails"}

# (pattern, weight, tag). Phrases outrank single words and carry event tags.
PHRASES: list[tuple[re.Pattern, float, str]] = [
    (r"\braises? (concerns?|doubts?|questions?|alarm)\b", -1.5, "concern"),
    (r"\b(beats?|beat|tops?|topped|exceed(s|ed)?|surpass(es|ed)?|crush(es|ed)?)\b.{0,40}\b(estimates?|expectations|forecasts?|consensus|views?)\b", 2.0, "earnings_beat"),
    (r"\bmiss(es|ed)?\b.{0,40}\b(estimates?|expectations|forecasts?|consensus|views?)\b", -2.0, "earnings_miss"),
    (r"\b(raises?|raised|lifts?|lifted|boosts?|boosted|hikes?|hiked|ups)\b.{0,30}\b(guidance|outlook|forecast|dividend|price target|target)\b", 2.0, "guidance_up"),
    (r"\b(cuts?|lowers?|lowered|slash(es|ed)?|reduces?|reduced|withdraws?|withdrew|trims?|trimmed)\b.{0,30}\b(guidance|outlook|forecast|dividend|price target|target)\b", -2.0, "guidance_down"),
    (r"\bupgrade[sd]?\b", 1.0, "analyst_upgrade"),
    (r"\bdowngrade[sd]?\b", -1.0, "analyst_downgrade"),
    (r"\brecord (revenue|sales|profit|earnings|quarter|results|high)\b", 1.5, "record"),
    (r"\b(fda|regulatory) (approval|approves|clears)\b|\bwins? (fda|regulatory) approval\b", 2.0, "approval"),
    (r"\b(fda|regulator)\b.{0,30}\b(rejects?|declines?|complete response letter)\b", -2.5, "rejection"),
    (r"\b(share )?(buyback|repurchase)\b", 1.0, "buyback"),
    (r"\bto (be )?acquire[ds]?\b|\bagrees? to (buy|acquire)\b|\btakeover (bid|offer)\b", 0.5, "m&a"),
    (r"\b(sec|doj|ftc|justice department|attorney general)\b.{0,40}\b(probe|investigat\w*|charges?|sues?|lawsuit|subpoena)\b", -2.5, "regulatory_probe"),
    (r"\bchapter 11\b|\bfiles? for bankruptcy\b|\bbankruptcy (filing|protection)\b", -3.0, "bankruptcy"),
    (r"\bgoing concern\b", -3.0, "going_concern"),
    (r"\b(accounting|financial) (irregularit\w+|restatement)\b|\brestat(e|es|ed|ing) (earnings|results|financials)\b", -2.5, "accounting"),
    (r"\bshort[- ]seller\b|\bshort report\b", -1.5, "short_report"),
    (r"\b(ceo|cfo|chief executive|chief financial officer)\b.{0,40}\b(resigns?|steps? down|departs?|ousted|fired|exits?)\b", -1.5, "exec_departure"),
    (r"\b(trading )?halt(ed)?\b", -1.5, "halt"),
    # Insider trades (Lakonishok & Lee 2001; Cohen, Malloy & Pomorski 2012): purchases are the informative side.
    (r"\b(ceo|cfo|coo|cto|chair(man|woman)?|founder|directors?|insiders?|executives?|chief \w+ officer)\b"
     r".{0,40}\b(sells?|sold|selling|unloads?|unloaded|dumps?|dumped|offloads?|files? to sell|filed to sell)\b",
     -1.0, "insider_selling"),
    (r"\b(ceo|cfo|coo|cto|chair(man|woman)?|founder|directors?|insiders?|executives?|chief \w+ officer)\b"
     r".{0,40}\b(buys?|bought|buying|purchases?|purchased|adds? to (his|her|their) stake)\b(?! ?back)",
     1.5, "insider_buying"),
    (r"\bdelist(ed|ing)?\b", -3.0, "delisting"),
    (r"\bdata breach\b|\bcyber ?attack\b", -1.5, "breach"),
    (r"\bmass layoffs?\b|\bjob cuts\b", -1.0, "layoffs"),
    (r"\bprice target\b.{0,25}\b(raised|increased|hiked|boosted)\b", 1.5, "pt_raise"),
    (r"\bprice target\b.{0,25}\b(cut|lowered|reduced|slashed)\b", -1.5, "pt_cut"),
    (r"\bdividend (increase|hike)\b|\bincreases? (its |the )?dividend\b", 1.5, "dividend_up"),
    (r"\b(suspends?|eliminates?) (its |the )?dividend\b", -2.5, "dividend_cut"),
]
PHRASES = [(re.compile(p, re.I), w, tag) for p, w, tag in PHRASES]  # type: ignore[misc]

SEVERE_TAGS = {"bankruptcy", "going_concern", "regulatory_probe", "accounting", "delisting",
               "guidance_down", "halt", "dividend_cut", "rejection"}

TOKEN_RE = re.compile(r"[a-z][a-z'\-]+")


@lru_cache(maxsize=4)
def load_lm_dictionary(path: str) -> tuple[frozenset[str], frozenset[str]]:
    """Load the Loughran-McDonald Master Dictionary CSV (Word, Negative,
    Positive, ...). A positive year value means the word is in the list."""
    pos, neg = set(), set()
    p = Path(path).expanduser()
    if not p.is_file():
        return frozenset(), frozenset()
    with p.open(newline="", encoding="utf-8", errors="ignore") as fh:
        for row in csv.DictReader(fh):
            word = (row.get("Word") or row.get("word") or "").strip().lower()
            if not word:
                continue
            try:
                if float(row.get("Positive") or 0) > 0:
                    pos.add(word)
                if float(row.get("Negative") or 0) > 0:
                    neg.add(word)
            except ValueError:
                continue
    return frozenset(pos), frozenset(neg)


class LexiconScorer:
    """Finance-lexicon scorer with phrase rules and negation handling."""

    name = "lexicon"

    def __init__(self, lm_dictionary_path: str = ""):
        self.pos, self.neg = set(POSITIVE), set(NEGATIVE)
        if lm_dictionary_path:
            lm_pos, lm_neg = load_lm_dictionary(lm_dictionary_path)
            self.pos |= lm_pos
            self.neg |= lm_neg

    def score_text(self, text: str) -> tuple[float, tuple[str, ...]]:
        if not text:
            return 0.0, ()
        lowered = text.lower()
        raw, tags = 0.0, []
        masked = lowered
        for pat, weight, tag in PHRASES:
            hits = list(pat.finditer(masked))
            if hits:
                raw += weight
                tags.append(tag)
                for m in hits:  # don't double count the words inside the phrase
                    masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
        tokens = TOKEN_RE.findall(masked)
        for i, tok in enumerate(tokens):
            w = 0.0
            if tok in self.pos:
                w = 1.0
            elif tok in self.neg:
                w = -1.0
            if w == 0.0:
                continue
            if any(t in NEGATORS for t in tokens[max(0, i - 3):i]):
                w = -w * (0.5 if w < 0 else 1.0)  # "not weak" is only mildly positive
            raw += w * 0.6
        return math.tanh(raw / 2.0), tuple(tags)

    def score_items(self, items: list[NewsItem]) -> list[NewsItem]:
        for it in items:
            head, head_tags = self.score_text(it.headline)
            body, body_tags = self.score_text(it.summary) if it.summary else (0.0, ())
            it.score = float(np.clip(0.7 * head + 0.3 * body if it.summary else head, -1, 1))
            it.tags = tuple(dict.fromkeys(head_tags + body_tags))
        return items


class FinBertScorer(LexiconScorer):
    """ProsusAI/finbert via HuggingFace transformers; falls back to the lexicon."""

    name = "finbert"

    def __init__(self, lm_dictionary_path: str = ""):
        super().__init__(lm_dictionary_path)
        from transformers import pipeline  # noqa: WPS433 (optional dependency)
        self._pipe = pipeline("text-classification", model="ProsusAI/finbert", top_k=None,
                              truncation=True)

    def score_items(self, items: list[NewsItem]) -> list[NewsItem]:
        if not items:
            return items
        super().score_items(items)  # for event tags
        outputs = self._pipe([it.headline for it in items], batch_size=16)
        for it, out in zip(items, outputs):
            probs = {d["label"].lower(): d["score"] for d in out}
            it.score = float(probs.get("positive", 0) - probs.get("negative", 0))
        return items


def make_scorer(backend: str = "lexicon", lm_dictionary_path: str = "") -> LexiconScorer:
    if backend == "finbert":
        try:
            return FinBertScorer(lm_dictionary_path)
        except Exception:
            pass
    return LexiconScorer(lm_dictionary_path)


def session_dates(items: list[NewsItem], trading_index: pd.DatetimeIndex) -> np.ndarray:
    """Trading date on which each item first becomes actionable (−1 if
    outside the index). After-close and weekend news roll forward."""
    if not items or len(trading_index) == 0:
        return np.array([], dtype=int)
    ts = pd.DatetimeIndex([it.published for it in items]).tz_convert("America/New_York")
    after_close = (ts.hour * 60 + ts.minute) >= 16 * 60
    day = ts.tz_localize(None).normalize() + pd.to_timedelta(after_close.astype(int), unit="D")
    pos = trading_index.searchsorted(day, side="left")
    pos = np.where(pos >= len(trading_index), -1, pos)
    return pos


def daily_sentiment(items: list[NewsItem], trading_index: pd.DatetimeIndex,
                    half_life: float = 1.5) -> pd.DataFrame:
    """Aggregate scored items into causal daily features."""
    cols = ["sent_mean", "sent_min", "news_count", "sent_decay", "news_abn", "news_severe"]
    out = pd.DataFrame(np.nan, index=trading_index, columns=cols)
    if not items:
        return out
    pos = session_dates(items, trading_index)
    scores = np.array([it.score if it.score is not None else 0.0 for it in items])
    weight = np.array([float(getattr(it, "relevance", 1.0)) for it in items])
    relevant = weight >= 0.5
    severe = np.array([float(bool(set(it.tags) & SEVERE_TAGS)) for it in items]) * relevant
    keep = pos >= 0
    frame = pd.DataFrame({"pos": pos[keep], "ws": (scores * weight)[keep], "w": weight[keep],
                          "rel_score": np.where(relevant, scores, np.nan)[keep], "severe": severe[keep]})
    g = frame.groupby("pos")
    n = len(trading_index)
    count = np.zeros(n)
    ssum = np.zeros(n)
    wsum = np.zeros(n)
    smin = np.full(n, np.nan)
    sev = np.zeros(n)
    idx = g.size().index.to_numpy()
    count[idx] = g.size().to_numpy()
    ssum[idx] = g["ws"].sum().to_numpy()
    wsum[idx] = g["w"].sum().to_numpy()
    smin[idx] = g["rel_score"].min().to_numpy()
    sev[idx] = g["severe"].max().to_numpy()
    decay = 0.5 ** (1 / half_life)
    s_acc, n_acc = 0.0, 0.0
    sent_decay = np.zeros(n)
    for t in range(n):
        s_acc = s_acc * decay + ssum[t]
        n_acc = n_acc * decay + wsum[t]
        sent_decay[t] = s_acc / (n_acc + 1.0)  # shrink toward 0 when news is thin
    smin = np.where(np.isnan(smin), 0.0, smin)
    out["sent_mean"] = np.where(wsum > 0, ssum / np.maximum(wsum, 1e-9), 0.0)
    out["sent_min"] = np.where(count > 0, smin, 0.0)
    out["news_count"] = count
    out["sent_decay"] = sent_decay
    base = pd.Series(count, index=trading_index).rolling(20, min_periods=5).mean().shift(1)
    out["news_abn"] = np.log1p(count) - np.log1p(base.to_numpy())
    out["news_severe"] = pd.Series(sev, index=trading_index).rolling(3, min_periods=1).max().to_numpy()
    first = int(idx.min()) if len(idx) else n
    out.iloc[:first] = np.nan  # no coverage before the first headline we have
    return out
