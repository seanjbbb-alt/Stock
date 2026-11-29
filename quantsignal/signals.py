"""End-to-end signal engine: data → features → validated model → backtest →
news overlay / veto → skill gate → recommendation and target size."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtest import BacktestResult, annualized_vol, portfolio_backtest, run_backtest
from .config import Settings
from .data import DataError, get_analyst_actions, get_earnings, get_news, get_prices, synthetic_ohlcv
from .data.news import NewsItem
from .features import SENTIMENT_COLUMNS, build_features
from .features.events import days_to_next_earnings
from .features.fibonacci import current_levels
from .features.sentiment import SEVERE_TAGS, daily_sentiment, make_scorer
from .features.technical import atr
from .labeling import excess_forward_return, forward_return, make_labels
from .model import DirectionModel, WalkForwardResult, assemble, fit_final, walk_forward
from .risk import position_size


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@dataclass
class SymbolAnalysis:
    symbol: str
    last_date: pd.Timestamp
    last_close: float
    prob_model: float
    prob_final: float
    news_score: float
    news: list[NewsItem]
    veto: str | None
    drivers: list[dict]
    fib: dict
    atr: float
    ann_vol: float
    oos: dict
    backtest: BacktestResult | None
    skill_ok: bool
    skill_reasons: list[str]
    tradable: bool
    recommendation: str
    reasons: list[str]
    target_size: float
    days_to_earnings: float | None
    prices: pd.DataFrame = field(repr=False, default=None)
    features: pd.DataFrame = field(repr=False, default=None)
    prob_raw: float = float("nan")  # before calibration

    @property
    def display_signal(self) -> str:
        """What to show people: never a bare BUY/SELL without proven skill."""
        if not self.skill_ok:
            return "NO EDGE"
        if self.veto:
            return f"{self.recommendation} (news veto)"
        return self.recommendation
    analyst_actions: pd.DataFrame = field(repr=False, default=None)


@dataclass
class UniverseAnalysis:
    analyses: dict[str, SymbolAnalysis]
    wf: WalkForwardResult | None
    portfolio: BacktestResult | None
    errors: dict[str, str]
    sentiment_mode: str  # "trained" | "overlay"
    n_features: int
    model: DirectionModel | None = None
    evidence: dict = field(default_factory=dict)  # model-level proof of skill (see model_evidence)

    def table(self) -> pd.DataFrame:
        rows = []
        for a in self.analyses.values():
            bt = a.backtest.metrics if a.backtest else {}
            rows.append({
                "symbol": a.symbol, "date": a.last_date.date(), "close": round(a.last_close, 2),
                "p_up_model": round(a.prob_model, 3), "p_up_final": round(a.prob_final, 3),
                "news": round(a.news_score, 2), "signal": a.display_signal,
                "tradable": a.tradable, "size": round(a.target_size, 2),
                "oos_auc": round(a.oos.get("auc_folds", a.oos.get("auc", float("nan"))), 3),
                "bt_sharpe": round(bt.get("sharpe", float("nan")), 2),
                "bh_sharpe": round(a.backtest.benchmark_metrics.get("sharpe", float("nan")), 2) if a.backtest else float("nan"),
                "bt_trades": bt.get("n_trades", 0),
            })
        df = pd.DataFrame(rows)
        return df.sort_values("p_up_final", ascending=False).reset_index(drop=True) if not df.empty else df


@dataclass
class Prepared:
    prices: dict[str, pd.DataFrame]
    news: dict[str, list]
    earnings: dict[str, pd.DataFrame | None]
    features: dict[str, pd.DataFrame]
    ds: object  # model.Dataset | None
    mode: str
    errors: dict[str, str]


def model_evidence(wf: WalkForwardResult, portfolio: BacktestResult | None, s: Settings) -> dict:
    """Model-level skill test, applied *before* any per-symbol check.

    With many symbols, a few always pass per-symbol checks by luck. So the
    model as a whole must first show (a) ranking skill whose block-bootstrap
    90% interval excludes a coin flip and (b) statistically significant
    timing alpha for the portfolio it would actually trade."""
    from .research import auc_confidence

    ev: dict = {"reasons": []}
    ev["auc"] = wf.metrics.get("auc_folds", float("nan"))
    if not (ev["auc"] >= s.min_oos_auc):
        ev["reasons"].append(f"out-of-sample AUC {ev['auc']:.3f} < {s.min_oos_auc}")
    _, lo, hi = auc_confidence(wf.oos, block=max(21, 2 * s.horizon), seed=s.random_state)
    ev["auc_ci"] = (lo, hi)
    if s.require_auc_ci and not (lo > 0.5):
        ev["reasons"].append(f"AUC 90% CI {lo:.3f}–{hi:.3f} includes a coin flip (0.5)")
    pm = portfolio.metrics if portfolio is not None else {}
    ev["alpha_ann"], ev["alpha_t"] = pm.get("alpha_ann", float("nan")), pm.get("alpha_t", float("nan"))
    if not (ev["alpha_t"] >= s.min_alpha_t):
        ev["reasons"].append(f"portfolio timing alpha {ev['alpha_ann']:+.2%}/yr is not significantly positive "
                             f"(t = {ev['alpha_t']:.2f} < {s.min_alpha_t})")
    ev["ok"] = not ev["reasons"]
    return ev


class SignalEngine:
    def __init__(self, settings: Settings, price_fn=None, news_fn=None, earnings_fn=None, analyst_fn=None):
        self.s = settings
        self.price_fn = price_fn or (lambda sym: get_prices(sym, settings))
        self.news_fn = news_fn or (lambda sym, hist: get_news(sym, settings, historical=hist))
        self.earnings_fn = earnings_fn or (lambda sym: get_earnings(sym, settings))
        self.analyst_fn = analyst_fn or (lambda sym: get_analyst_actions(sym, settings))
        self.scorer = make_scorer(settings.sentiment_backend, settings.lm_dictionary_path)

    # ---------------------------------------------------------------- data
    def _benchmark(self) -> pd.DataFrame | None:
        try:
            if self.s.data_source == "synthetic":
                return synthetic_ohlcv(self.s.benchmark, signal_strength=self.s.synthetic_signal)
            return self.price_fn(self.s.benchmark)
        except DataError:
            return None

    def _load(self, symbols, progress=None):
        prices, news, earnings, errors = {}, {}, {}, {}
        self.analysts: dict[str, pd.DataFrame | None] = {}
        historical = self.s.has_alpaca_keys and self.s.data_source != "synthetic"
        for i, sym in enumerate(symbols):
            if progress:
                progress(0.3 * i / max(len(symbols), 1), f"Loading {sym}")
            try:
                df = self.price_fn(sym)
                if len(df) < self.s.min_train_days // 2:
                    raise DataError(f"only {len(df)} days of history")
                prices[sym] = df
            except DataError as exc:
                errors[sym] = str(exc)
                continue
            try:
                items = self.news_fn(sym, historical)
            except Exception as exc:  # news is optional
                items = []
                errors.setdefault(f"{sym} news", str(exc))
            news[sym] = self.scorer.score_items(items)
            try:
                earnings[sym] = self.earnings_fn(sym)
            except Exception:
                earnings[sym] = None
            try:
                self.analysts[sym] = self.analyst_fn(sym)
            except Exception:
                self.analysts[sym] = None
        return prices, news, earnings, errors

    # ------------------------------------------------------------ pipeline
    def prepare(self, symbols: list[str], progress=None) -> "Prepared | None":
        """Load data and build the pooled, labelled dataset (no model yet)."""
        symbols = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
        bench = self._benchmark()
        prices, news, earnings, errors = self._load(symbols, progress)
        if not prices:
            return Prepared({}, {}, {}, {}, None, "overlay", errors)
        feats, labels, fwds = {}, {}, {}
        for sym, df in prices.items():
            if progress:
                progress(0.3 + 0.2 * len(feats) / len(prices), f"Features {sym}")
            feats[sym] = build_features(df, self.s.horizon, bench=bench, news_items=news[sym],
                                        earnings=earnings.get(sym), analyst_actions=self.analysts.get(sym))
            excess = self.s.label_target == "excess" and bench is not None
            bclose = bench["close"] if excess else None
            labels[sym] = make_labels(df, self.s.horizon, self.s.label_method, self.s.label_threshold,
                                      bench_close=bclose)
            fwds[sym] = (excess_forward_return(df["close"], bclose, self.s.horizon) if excess
                         else forward_return(df["close"], self.s.horizon))

        # Train on sentiment only if we actually have its history.
        covered = sum(int(f["sent_decay"].notna().sum()) for f in feats.values())
        total = sum(len(f) for f in feats.values())
        mode = "trained" if total and covered / total >= self.s.min_sentiment_coverage else "overlay"
        model_feats = {s: (f if mode == "trained" else f.drop(columns=SENTIMENT_COLUMNS, errors="ignore"))
                       for s, f in feats.items()}
        ds = assemble(model_feats, labels, fwds)
        return Prepared(prices, news, earnings, feats, ds, mode, errors)

    def run(self, symbols: list[str], progress=None, importance: bool = False) -> UniverseAnalysis:
        prep = self.prepare(symbols, progress)
        prices, news, earnings, feats, ds, mode, errors = (prep.prices, prep.news, prep.earnings,
                                                          prep.features, prep.ds, prep.mode, prep.errors)
        if ds is None:
            return UniverseAnalysis({}, None, None, errors, "overlay", 0)
        if progress:
            progress(0.55, "Walk-forward validation")
        wf = walk_forward(ds, self.s, importance=importance,
                          progress=(lambda x: progress(0.55 + 0.3 * x, "Walk-forward validation")) if progress else None)
        if progress:
            progress(0.88, "Fitting final model")
        model = fit_final(ds, self.s)

        oos_probs = {sym: g.droplevel("symbol")["prob"] for sym, g in wf.oos.groupby(level="symbol")}
        portfolio = None
        try:
            portfolio = portfolio_backtest(prices, oos_probs, self.s)
        except ValueError:
            pass

        self._evidence = model_evidence(wf, portfolio, self.s)
        analyses = {}
        for sym, df in prices.items():
            try:
                analyses[sym] = self._analyze_symbol(sym, df, ds, model, wf, oos_probs.get(sym),
                                                     news[sym], earnings.get(sym), mode, feats[sym])
            except Exception as exc:  # keep the scan alive if one symbol breaks
                errors[sym] = f"analysis failed: {exc}"
        if progress:
            progress(1.0, "Done")
        return UniverseAnalysis(analyses, wf, portfolio, errors, mode, ds.X.shape[1], model, self._evidence)

    def _analyze_symbol(self, sym, df, ds, model, wf, oos_prob, items, earn, mode, raw_feats):
        s = self.s
        x_last = ds.X.xs(sym, level="symbol").iloc[[-1]]
        prob_raw = float(model.predict_proba(x_last)[0])
        cal = wf.calibrator
        prob_model = float(cal.transform([prob_raw])[0]) if cal is not None else prob_raw
        drivers = model.explain(x_last)

        # ---- news: recent decayed sentiment, overlay and veto
        recent_cut = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=s.news_lookback_days)
        recent = [n for n in items if n.published >= recent_cut]
        daily = daily_sentiment(items, df.index) if items else None
        w = np.array([n.relevance for n in recent], float)
        news_score = float(np.dot(w, [n.score or 0.0 for n in recent]) / w.sum()) if recent and w.sum() > 0 else 0.0
        if daily is not None and not recent and pd.notna(daily["sent_decay"].iloc[-1]):
            news_score = float(daily["sent_decay"].iloc[-1])
        prob_final = prob_model
        reasons: list[str] = []
        if mode == "overlay" and recent:
            shrink = w.sum() / (w.sum() + 2)  # few or off-topic headlines → smaller shift
            prob_final = sigmoid(logit(prob_model) + s.news_overlay_weight * news_score * shrink)
            reasons.append(f"news overlay {news_score:+.2f} over {len(recent)} headline(s) → "
                           f"P(up) {prob_model:.3f}→{prob_final:.3f}")
        veto = None
        bad = [n for n in recent if (set(n.tags) & SEVERE_TAGS) and (n.score or 0) <= s.news_veto_score
               and n.relevance >= 0.5]  # a story mainly about another company can't veto this one
        if bad:
            veto = f"severe negative news: \"{bad[0].headline[:90]}\""

        # ---- out-of-sample evidence for this symbol
        bt = None
        if oos_prob is not None and len(oos_prob.dropna()) > 20:
            bt = run_backtest(df, oos_prob, s, symbol=sym)
        sym_oos = wf.per_symbol.get(sym, {})
        skill_reasons = []
        sym_auc = sym_oos.get("auc_folds", sym_oos.get("auc", float("nan")))
        evidence = getattr(self, "_evidence", None) or {"ok": True, "reasons": []}
        if not evidence["ok"]:  # details live in UniverseAnalysis.evidence
            skill_reasons.append("model has no proven edge")
        if not (sym_auc >= 0.5):
            skill_reasons.append(f"{sym} OOS AUC {sym_auc:.3f} below coin-flip")
        if bt is None:
            skill_reasons.append("no out-of-sample backtest")
        else:
            if not (bt.metrics["sharpe"] >= s.min_oos_sharpe):
                skill_reasons.append(f"OOS Sharpe after costs {bt.metrics['sharpe']:.2f} < {s.min_oos_sharpe}")
            if not (bt.metrics.get("alpha_ann", float("nan")) > 0):
                skill_reasons.append(f"no timing alpha vs buy-and-hold (alpha {bt.metrics.get('alpha_ann', float('nan')):+.2%}/yr)")
            if bt.metrics["n_trades"] < s.min_oos_trades:
                skill_reasons.append(f"only {bt.metrics['n_trades']} OOS trades (< {s.min_oos_trades})")
        skill_ok = not skill_reasons

        dte = days_to_next_earnings(earn)
        blackout = dte is not None and dte <= s.earnings_blackout_days

        # ---- recommendation
        p = prob_final
        if p >= s.p_full:
            rec = "STRONG BUY"
        elif p >= s.p_enter:
            rec = "BUY"
        elif p >= s.p_exit:
            rec = "HOLD"
        elif p > 1 - s.p_full:
            rec = "SELL"
        else:
            rec = "STRONG SELL"
        tradable = skill_ok and veto is None and not blackout
        if veto:
            reasons.append(f"VETO: {veto}")
        if blackout:
            reasons.append(f"earnings in {dte:.1f} days — no new entries")
        if not skill_ok:
            reasons.append("NO PROVEN EDGE: " + "; ".join(skill_reasons))

        ann_vol = float(annualized_vol(df).iloc[-1])
        aw = al = None
        if bt is not None and not bt.trades.empty:
            r = bt.trades["return"]
            if (r > 0).sum() >= 5 and (r < 0).sum() >= 5:
                aw, al = float(r[r > 0].mean()), float(-r[r < 0].mean())
        size = position_size(p, ann_vol, s, avg_win=aw, avg_loss=al) if (tradable and p >= s.p_enter) else 0.0

        return SymbolAnalysis(
            symbol=sym, last_date=df.index[-1], last_close=float(df["close"].iloc[-1]),
            prob_model=prob_model, prob_final=prob_final, news_score=news_score, news=items,
            veto=veto, drivers=drivers, fib=current_levels(df), atr=float(atr(df).iloc[-1]),
            ann_vol=ann_vol, oos=sym_oos, backtest=bt, skill_ok=skill_ok,
            skill_reasons=skill_reasons, tradable=tradable, recommendation=rec, reasons=reasons,
            target_size=size, days_to_earnings=dte, prices=df, features=raw_feats, prob_raw=prob_raw,
            analyst_actions=self.analysts.get(sym))
