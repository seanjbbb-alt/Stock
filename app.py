"""QuantSignal dashboard —  streamlit run app.py"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from quantsignal.broker import BrokerError, make_broker
from quantsignal.cli import DEFAULT_UNIVERSE
from quantsignal.config import Settings, save_env
from quantsignal.data import get_prices
from quantsignal.features.sentiment import daily_sentiment
from quantsignal.ledger import record, score
from quantsignal.metrics import reliability_table
from quantsignal.research import run_research
from quantsignal.signals import SignalEngine, UniverseAnalysis
from quantsignal.trader import CycleReport, Trader

# Palette (validated categorical slots 1–2; candle up/down use green/red with
# body direction as the secondary cue).
STRAT, BENCH, MA = "#257de0", "#f47230", "#6a4ce2"
UP, DOWN, NEUTRAL = "#008a17", "#ec4647", "#8a8a8a"

st.set_page_config(page_title="QuantSignal", page_icon="📈", layout="wide")
ENV_PATH = Path(__file__).with_name(".env")


def _secrets_to_env() -> None:
    """On Streamlit Community Cloud, keys live in the app's Secrets; expose
    root-level ones as environment variables for Settings.from_env()."""
    try:
        for k, v in st.secrets.items():
            if isinstance(v, (str, int, float, bool)):
                os.environ.setdefault(k, str(v))
    except Exception:  # no secrets configured
        pass


_secrets_to_env()


def accounts_panel(s: Settings) -> None:
    """Sidebar form to connect Alpaca and alerts without editing files."""
    with st.sidebar.expander("🔑 Connect your accounts", expanded=False):
        st.caption("Saved only on this computer, in the `.env` file next to the app (never uploaded). "
                   "Hosting on Streamlit Cloud? Put the same names in *App settings → Secrets* instead.")
        st.markdown(f"Alpaca: {'✅ connected' if s.has_alpaca_keys else '❌ not connected'} · "
                    f"Alerts: {'✅' if (s.notify_webhook_url or s.telegram_bot_token) else '—'}")
        with st.form("accounts"):
            key_id = st.text_input("Alpaca API key ID", type="password", placeholder="PK…")
            secret = st.text_input("Alpaca secret key", type="password")
            paper = st.checkbox("Paper trading account (recommended)", value=s.alpaca_paper)
            webhook = st.text_input("Slack/Discord webhook URL (optional)", type="password")
            tg_token = st.text_input("Telegram bot token (optional)", type="password")
            tg_chat = st.text_input("Telegram chat id (optional)")
            if st.form_submit_button("Save"):
                updates = {k: v.strip() for k, v in {
                    "APCA_API_KEY_ID": key_id, "APCA_API_SECRET_KEY": secret,
                    "QS_NOTIFY_WEBHOOK_URL": webhook, "QS_TELEGRAM_BOT_TOKEN": tg_token,
                    "QS_TELEGRAM_CHAT_ID": tg_chat}.items() if v.strip()}
                updates["APCA_API_BASE_URL"] = ("https://paper-api.alpaca.markets" if paper
                                                else "https://api.alpaca.markets")
                try:
                    save_env(updates, ENV_PATH)
                    st.success("Saved. Reloading…")
                    st.rerun()
                except OSError as exc:
                    st.error(f"Could not write {ENV_PATH.name}: {exc}. Use Secrets / environment variables instead.")
        st.caption("Get free paper-trading keys at alpaca.markets → Paper Trading → API Keys.")


# --------------------------------------------------------------- settings UI
def sidebar_settings() -> tuple[Settings, list[str], str]:
    base = Settings.from_env(ENV_PATH)
    sb = st.sidebar
    sb.title("📈 QuantSignal")
    source = sb.selectbox("Market data", ["auto", "yahoo", "alpaca", "csv", "synthetic"],
                          index=["auto", "yahoo", "alpaca", "csv", "synthetic"].index(base.data_source),
                          help="'synthetic' = offline demo data with a planted signal")
    symbols = sb.text_area("Symbols (pooled for training)", ", ".join(DEFAULT_UNIVERSE[:6]), height=80)
    syms = [s.strip().upper() for s in symbols.replace("\n", ",").split(",") if s.strip()]
    horizon = sb.slider("Forecast horizon (trading days)", 1, 21, base.horizon)
    target = sb.radio("Predict", ["absolute", "excess"], index=0 if base.label_target == "absolute" else 1,
                      format_func=lambda v: "Stock goes up" if v == "absolute" else "Stock beats the market (SPY)",
                      horizontal=True, help="'Beats the market' removes market-wide noise from the target")
    with sb.expander("Signal & risk rules"):
        p_enter = st.slider("Enter long at P(up) ≥", 0.50, 0.75, base.p_enter, 0.01)
        p_exit = st.slider("Exit long at P(up) <", 0.40, p_enter, min(base.p_exit, p_enter), 0.01)
        max_pos = st.slider("Max position (% equity)", 1, 50, int(base.max_position_pct * 100)) / 100
        max_gross = st.slider("Max gross exposure (% equity)", 10, 100, int(base.max_gross_exposure * 100)) / 100
        vol_target = st.slider("Vol target per position", 0.05, 0.50, base.vol_target, 0.01)
        stop = st.slider("Stop-loss (× ATR)", 0.5, 5.0, base.stop_atr_mult, 0.25)
        tp = st.slider("Take-profit (× ATR)", 0.5, 8.0, base.take_profit_atr_mult, 0.25)
        cost = st.number_input("Cost + slippage per side (bps)", 0.0, 50.0,
                               base.cost_bps + base.slippage_bps, 0.5)
        n_trials = st.number_input("Strategies you've tried (for Deflated Sharpe)", 1, 1000, base.n_trials)
    broker = sb.radio("Broker", ["local", "alpaca"], index=0 if base.broker == "local" else 1,
                      help="local = offline paper account; alpaca = Alpaca paper (or live if unlocked)")
    s = dataclasses.replace(base, data_source=source, horizon=horizon, label_target=target,
                            p_enter=p_enter, p_exit=p_exit,
                            max_position_pct=max_pos, max_gross_exposure=max_gross, vol_target=vol_target,
                            stop_atr_mult=stop, take_profit_atr_mult=tp, cost_bps=0.0,
                            slippage_bps=cost, n_trials=int(n_trials), broker=broker)
    if source == "synthetic":
        s.cache_dir = s.cache_dir / "demo"
    accounts_panel(s)
    return s, syms, json.dumps(dataclasses.asdict(s), default=str, sort_keys=True)


def settings_from_key(settings_key: str) -> Settings:
    s = Settings(**{k: v for k, v in json.loads(settings_key).items()
                    if k in {f.name for f in dataclasses.fields(Settings)}})
    s.cache_dir, s.csv_dir = Path(s.cache_dir), Path(s.csv_dir)
    return s


@st.cache_resource(show_spinner=False, max_entries=8)
def run_engine(symbols: tuple[str, ...], settings_key: str) -> UniverseAnalysis:
    s = settings_from_key(settings_key)
    bar = st.progress(0.0, "Starting…")
    uni = SignalEngine(s).run(list(symbols), progress=lambda f, m: bar.progress(min(f, 1.0), m),
                              importance=True)
    bar.empty()
    record(uni, s)  # dashboard forecasts count toward the live track record
    return uni


@st.cache_resource(show_spinner=False, max_entries=4)
def run_lab(symbols: tuple[str, ...], settings_key: str, include_only: bool):
    s = settings_from_key(settings_key)
    bar = st.progress(0.0, "Preparing data…")
    prep = SignalEngine(s).prepare(list(symbols), progress=lambda f, m: bar.progress(0.15 * min(f, 1.0), m))
    if prep.ds is None:
        bar.empty()
        return None
    res = run_research(prep.ds, prep.prices, s, include_only=include_only,
                       progress=lambda f, m: bar.progress(0.15 + 0.85 * min(f, 1.0), f"Experiment: {m}"))
    bar.empty()
    return res


def fmt_pct(x, signed=True):
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def fmt_num(x, d=2):
    return "n/a" if x is None or pd.isna(x) else f"{x:.{d}f}"


# ------------------------------------------------------------------- charts
def price_chart(a, horizon: int, s: Settings, oos: pd.DataFrame) -> go.Figure:
    df = a.prices.iloc[-160:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.04,
                        subplot_titles=("Price with Fibonacci retracements",
                                        f"Out-of-sample P(up in {horizon}d)"))
    fig.add_trace(go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"],
                                 close=df["close"], name="Price", increasing_line_color=UP,
                                 decreasing_line_color=DOWN, showlegend=False), 1, 1)
    for n, dash in ((50, "solid"), (200, "dot")):
        sma = a.prices["close"].rolling(n).mean().reindex(df.index)
        fig.add_trace(go.Scatter(x=df.index, y=sma, name=f"SMA {n}", mode="lines",
                                 line=dict(color=MA, width=2, dash=dash)), 1, 1)
    for ratio, level in a.fib["retracements"].items():
        fig.add_hline(y=level, line=dict(color=NEUTRAL, width=1, dash="dot"), row=1, col=1,
                      annotation_text=f"{ratio * 100:.1f}%  {level:.2f}",
                      annotation_position="right", annotation_font_size=10)
    if a.symbol in oos.index.get_level_values("symbol"):
        pr = oos.xs(a.symbol, level="symbol")["prob"].reindex(df.index)
        fig.add_trace(go.Scatter(x=pr.index, y=pr, name="P(up)", mode="lines", showlegend=False,
                                 line=dict(color=STRAT, width=2)), 2, 1)
    fig.add_hline(y=s.p_enter, line=dict(color=UP, width=1, dash="dash"), row=2, col=1,
                  annotation_text=f"enter {s.p_enter:.2f}", annotation_position="right")
    fig.add_hline(y=s.p_exit, line=dict(color=NEUTRAL, width=1, dash="dash"), row=2, col=1,
                  annotation_text=f"exit {s.p_exit:.2f}", annotation_position="right")
    fig.update_layout(height=620, margin=dict(l=10, r=90, t=40, b=10), hovermode="x unified",
                      xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.08))
    levels = list(a.fib["retracements"].values())
    lo, hi = min(df["low"].min(), *levels), max(df["high"].max(), *levels)
    pad = (hi - lo) * 0.04
    fig.update_yaxes(title_text="Price", range=[lo - pad, hi + pad], row=1, col=1)
    fig.update_yaxes(title_text="P(up)", range=[0.2, 0.8], row=2, col=1)
    return fig


def equity_chart(bt, title: str, label: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.05,
                        subplot_titles=(title, "Drawdown"))
    ends = (float(bt.equity.iloc[-1]), float(bt.benchmark_equity.iloc[-1]))
    span = max(float(bt.equity.max()), float(bt.benchmark_equity.max())) - min(
        float(bt.equity.min()), float(bt.benchmark_equity.min())) or 1.0
    close_ends = abs(ends[0] - ends[1]) < 0.06 * span  # separate labels that would collide
    for i, (series, name, color) in enumerate(((bt.equity, label, STRAT), (bt.benchmark_equity, "Buy & hold", BENCH))):
        fig.add_trace(go.Scatter(x=series.index, y=series, name=name, mode="lines",
                                 line=dict(color=color, width=2),
                                 hovertemplate="%{y:.3f}×<extra>" + name + "</extra>"), 1, 1)
        shift = 0
        if close_ends:
            higher = ends[i] >= ends[1 - i] if ends[0] != ends[1] else i == 0
            shift = 9 if higher else -9
        fig.add_annotation(x=series.index[-1], y=float(series.iloc[-1]), text=name, showarrow=False,
                           xanchor="left", xshift=6, yshift=shift, font=dict(size=11), row=1, col=1)
        dd = series / series.cummax() - 1
        fig.add_trace(go.Scatter(x=dd.index, y=dd, name=f"{name} drawdown", mode="lines",
                                 line=dict(color=color, width=1.5), showlegend=False,
                                 hovertemplate="%{y:.1%}<extra>" + name + "</extra>"), 2, 1)
    fig.update_layout(height=520, margin=dict(l=10, r=110, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.1))
    fig.update_yaxes(title_text="Growth of $1", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    return fig


def drivers_chart(drivers: list[dict]) -> go.Figure:
    d = pd.DataFrame(drivers).iloc[::-1]
    colors = [UP if c > 0 else DOWN for c in d["contribution"]]
    fig = go.Figure(go.Bar(x=d["contribution"], y=d["feature"], orientation="h", marker_color=colors,
                           text=[f"{c:+.3f}" for c in d["contribution"]], textposition="outside",
                           customdata=d["value"],
                           hovertemplate="%{y}<br>value %{customdata:.4f}<br>log-odds %{x:+.3f}<extra></extra>"))
    fig.update_layout(height=320, margin=dict(l=10, r=40, t=30, b=10),
                      title="What pushed this forecast (linear component, log-odds)")
    fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
    return fig


def sentiment_chart(items, index) -> go.Figure | None:
    daily = daily_sentiment(items, index)
    daily = daily[daily["news_count"] > 0].iloc[-120:]
    if daily.empty:
        return None
    colors = [UP if v > 0 else DOWN if v < 0 else NEUTRAL for v in daily["sent_mean"]]
    fig = go.Figure(go.Bar(x=daily.index, y=daily["sent_mean"], marker_color=colors,
                           customdata=daily["news_count"],
                           hovertemplate="%{x|%Y-%m-%d}<br>sentiment %{y:+.2f}<br>%{customdata:.0f} headline(s)<extra></extra>"))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title="Daily news sentiment (session-aligned)")
    fig.update_yaxes(range=[-1, 1])
    return fig


def reliability_chart(curves: dict[str, pd.DataFrame], title: str) -> go.Figure:
    """Predicted probability vs realised frequency (equal-count bins)."""
    fig = go.Figure()
    allx = pd.concat([c["mean_pred"] for c in curves.values() if len(c)] or [pd.Series([0.4, 0.6])])
    ally = pd.concat([c["frac_up"] for c in curves.values() if len(c)] or [pd.Series([0.4, 0.6])])
    lo, hi = float(min(allx.min(), ally.min())) - 0.02, float(max(allx.max(), ally.max())) + 0.02
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect calibration",
                             line=dict(color=NEUTRAL, width=1, dash="dash"), hoverinfo="skip"))
    for (name, tab), color in zip(curves.items(), (STRAT, BENCH)):
        if tab is None or tab.empty:
            continue
        fig.add_trace(go.Scatter(x=tab["mean_pred"], y=tab["frac_up"], mode="lines+markers", name=name,
                                 line=dict(color=color, width=2), marker=dict(size=9),
                                 customdata=tab["count"],
                                 hovertemplate="predicted %{x:.3f}<br>actual %{y:.3f}<br>%{customdata} forecasts"
                                               "<extra>" + name + "</extra>"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), title=title,
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(title_text="Predicted P(up)", range=[lo, hi])
    fig.update_yaxes(title_text="Share that actually went up", range=[lo, hi])
    return fig


def research_chart(table: pd.DataFrame, kind: str, title: str) -> go.Figure | None:
    t = table[table["kind"] == kind].iloc[::-1]
    if t.empty:
        return None
    plus = np.maximum(0, t["ci_high"] - t["delta_auc"])
    minus = np.maximum(0, t["delta_auc"] - t["ci_low"])
    fig = go.Figure(go.Bar(
        x=t["delta_auc"], y=t["family"], orientation="h", marker_color=STRAT,
        error_x=dict(type="data", symmetric=False, array=plus, arrayminus=minus, color=NEUTRAL, thickness=1.5),
        customdata=list(zip(t["ci_low"].astype(float), t["ci_high"].astype(float), t["verdict"],
                            t["n_features"].astype(int))),
        hovertemplate="%{y}<br>%{x:+.4f}  (90% CI %{customdata[0]:+.4f} … %{customdata[1]:+.4f})"
                      "<br>%{customdata[2]} · %{customdata[3]} features<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
    fig.update_layout(height=60 + 38 * len(t), margin=dict(l=10, r=20, t=40, b=10), title=title)
    fig.update_xaxes(tickformat="+.3f")
    return fig


# --------------------------------------------------------------------- tabs
def tab_scanner(uni: UniverseAnalysis, s: Settings):
    m = uni.wf.metrics
    pm = uni.portfolio.metrics if uni.portfolio else {}
    pb = uni.portfolio.benchmark_metrics if uni.portfolio else {}
    c = st.columns(5)
    c[0].metric("Out-of-sample AUC", fmt_num(m.get("auc_folds"), 3),
                help="Mean of per-fold AUCs. 0.50 = coin flip; >0.52 is meaningful at this sample size.")
    c[1].metric("Information coefficient", fmt_num(m.get("ic"), 3), help="Rank correlation of P(up) with realised forward return")
    c[2].metric("Hit rate when P≥0.55", fmt_pct(m.get("precision_at_55"), False),
                delta=f"{(m.get('precision_at_55', np.nan) - m.get('base_rate', np.nan)) * 100:+.1f} pts vs base",
                help="How often the stock actually rose when the model was confident")
    c[3].metric("Portfolio Sharpe (after costs)", fmt_num(pm.get("sharpe")), delta=f"B&H {fmt_num(pb.get('sharpe'))}",
                delta_color="off", delta_arrow="off")
    c[4].metric("Timing alpha / yr", fmt_pct(pm.get("alpha_ann")), delta=f"t = {fmt_num(pm.get('alpha_t'))}",
                delta_color="off", delta_arrow="off", help="Return not explained by simply holding the stocks")
    ev = getattr(uni, "evidence", None) or {}
    if ev:
        lo, hi = ev.get("auc_ci", (float("nan"), float("nan")))
        detail = (f"AUC 90% CI {fmt_num(lo, 3)}–{fmt_num(hi, 3)} · portfolio timing alpha "
                  f"{fmt_pct(ev.get('alpha_ann'))}/yr (t = {fmt_num(ev.get('alpha_t'))})")
        if ev.get("ok"):
            st.success(f"✅ **Proven edge** on data the model never saw — {detail}")
        else:
            st.warning("⚠️ **No proven edge — the app will not open new positions.**\n\n"
                       + "\n".join(f"- {r}" for r in ev.get("reasons", []))
                       + "\n\nThis is the most common honest outcome for liquid large caps. Try more symbols, "
                         "a longer horizon or *beats the market*, and see what the Research Lab finds.")
    st.caption(f"{len(uni.wf.folds)} purged walk-forward folds · {uni.n_features} features · "
               f"news: {'trained feature' if uni.sentiment_mode == 'trained' else 'overlay + veto (no news history to train on)'} · "
               f"horizon {s.horizon} days · probabilities "
               f"{'calibrated' if s.calibrate else 'uncalibrated'} (calibration error "
               f"{fmt_num(uni.wf.metrics_raw.get('ece'), 3)} → {fmt_num(m.get('ece'), 3)})")
    table = uni.table()
    st.dataframe(table, hide_index=True, column_config={
        "p_up_final": st.column_config.ProgressColumn("P(up) final", min_value=0.0, max_value=1.0, format="%.3f"),
        "tradable": st.column_config.CheckboxColumn("Tradable", help="passed the skill gate, no veto, no earnings blackout"),
        "size": st.column_config.NumberColumn("Sleeve size", help="fraction of one position slot (max position % of equity)", format="%.2f"),
    })
    for a in uni.analyses.values():
        if a.reasons:
            st.caption(f"**{a.symbol}** — " + " · ".join(a.reasons))
    for k, v in uni.errors.items():
        st.warning(f"{k}: {v}")


def tab_symbol(uni: UniverseAnalysis, s: Settings):
    sym = st.selectbox("Symbol", list(uni.analyses))
    a = uni.analyses[sym]
    c = st.columns(5)
    c[0].metric(f"P(up in {s.horizon}d)", f"{a.prob_final:.1%}", delta=f"model {a.prob_model:.1%}", delta_color="off", delta_arrow="off")
    c[1].metric("Signal", a.display_signal,
                delta="tradable" if a.tradable else f"model leans {a.recommendation}",
                delta_color="normal" if a.tradable else "off", delta_arrow="off")
    c[2].metric("Suggested position", f"{a.target_size * s.max_position_pct:.1%}", delta="of equity",
                delta_color="off", delta_arrow="off")
    bt = a.backtest.metrics if a.backtest else {}
    c[3].metric("OOS Sharpe (after costs)", fmt_num(bt.get("sharpe")),
                delta=f"B&H {fmt_num(a.backtest.benchmark_metrics.get('sharpe')) if a.backtest else 'n/a'}", delta_color="off", delta_arrow="off")
    c[4].metric("Last close", f"{a.last_close:,.2f}", delta=f"ATR {a.atr:.2f} · vol {a.ann_vol:.0%}", delta_color="off", delta_arrow="off")
    for r in a.reasons:
        st.info(r)
    st.plotly_chart(price_chart(a, s.horizon, s, uni.wf.oos))
    left, right = st.columns([1.1, 1])
    with left:
        st.plotly_chart(drivers_chart(a.drivers))
    with right:
        st.markdown("**Latest feature snapshot**")
        f = a.features.iloc[-1]
        groups = {
            "Fibonacci": [c for c in f.index if c.startswith("fib_")],
            "Sequence / Markov": [c for c in f.index if c.startswith(("mc1_", "mc2_", "knn_", "streak", "runs_"))],
            "Quant": ["hurst_128", "vr_5", "autocorr_1", "zscore_20", "kalman_snr", "perm_entropy", "vol_ratio", "beta_63"],
            "Technical": ["rsi_14", "rsi_2", "macd_hist", "bb_pctb", "adx_14", "dist_sma_200", "dist_52w_high", "mom_12_1"],
            "Regime (HMM)": [c for c in f.index if "hmm_" in c],
            "Analysts & earnings": [c for c in f.index if c.startswith(("analyst_", "earn_", "days_since_earn"))],
        }
        g = st.segmented_control("Group", list(groups), default="Fibonacci", key="fgroup") or "Fibonacci"
        cols = [c for c in groups[g] if c in f.index]
        st.dataframe(pd.DataFrame({"feature": cols, "value": [f[c] for c in cols]}), hide_index=True, height=300)
    acts = getattr(a, "analyst_actions", None)
    if acts is not None and len(acts):
        with st.expander(f"Analyst actions ({len(acts)} on record, latest first)"):
            show = acts.sort_index(ascending=False).head(25).reset_index()
            show["when"] = show["when"].dt.strftime("%Y-%m-%d %H:%M")
            st.dataframe(show, hide_index=True)
    if uni.wf.importance is not None and len(uni.wf.importance):
        with st.expander("Permutation importance (pooled model, last fold)"):
            imp = uni.wf.importance.head(20).rename("AUC drop when shuffled").to_frame()
            st.dataframe(imp)


def tab_backtest(uni: UniverseAnalysis, s: Settings):
    st.markdown("Every trade below used a model that **had not seen** that period "
                "(purged walk-forward). Fills at next open, costs on every change in exposure.")
    if uni.portfolio:
        st.plotly_chart(equity_chart(uni.portfolio, "Portfolio (live allocation rules) vs equal-weight buy & hold", "Strategy"))
        pm, pb = uni.portfolio.metrics, uni.portfolio.benchmark_metrics
        rows = ["cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "alpha_ann", "alpha_t", "psr", "dsr",
                "n_trades", "hit_rate", "payoff_ratio", "avg_hold_days", "stop_exits", "target_exits",
                "signal_exits", "avg_exposure", "turnover_per_year", "kill_switch_days"]
        st.dataframe(pd.DataFrame({"strategy": [pm.get(k) for k in rows], "buy & hold": [pb.get(k) for k in rows]},
                                  index=rows).astype(float).round(3))
        st.caption("PSR = probability the true Sharpe > 0. DSR deflates it for the number of strategies you tried "
                   "(set in the sidebar). Below ~0.95 the edge is not statistically convincing. Exits: stop / "
                   "target are the bracket legs, signal = P(up) fell below the exit threshold.")
    oos = uni.wf.oos.dropna(subset=["y"])
    st.plotly_chart(reliability_chart({"Calibrated (used for trading)": reliability_table(oos["prob"], oos["y"]),
                                       "Raw model": reliability_table(oos["prob_raw"], oos["y"])},
                                      "Calibration: when the model says X%, how often did the stock rise?"))
    sym = st.selectbox("Per-symbol backtest", [k for k, a in uni.analyses.items() if a.backtest], key="btsym")
    if sym:
        a = uni.analyses[sym]
        st.plotly_chart(equity_chart(a.backtest, f"{sym}: strategy sleeve vs buy & hold", "Strategy"))
        st.dataframe(a.backtest.trades.tail(50), hide_index=True)
    folds = pd.DataFrame(uni.wf.folds)
    if not folds.empty:
        with st.expander("Walk-forward folds"):
            st.dataframe(folds[["fold", "train_start", "train_end", "test_start", "test_end", "n", "auc", "accuracy",
                                "ic", "ece", "calib_slope"]], hide_index=True)


def tab_research(syms: list[str], s: Settings, key: str):
    st.markdown("Which feature families **actually** predict for these symbols? Each experiment is a full purged "
                "walk-forward run. **Without X**: drop one family — if out-of-sample AUC reliably falls, X adds "
                "information. **Only X**: the family alone. Bars show the effect, whiskers the 90% block-bootstrap "
                "confidence interval; a whisker crossing zero means *not proven*.")
    quick = st.toggle("Quick mode (only leave-one-family-out, about half the time)", value=True)
    if st.button("Run experiments", type="primary"):
        st.session_state["lab_key"] = (tuple(syms), key, not quick)
    lab_key = st.session_state.get("lab_key")
    if not lab_key or lab_key != (tuple(syms), key, not quick):
        st.caption("Takes a few minutes: roughly 2× (number of families) + 1 full walk-forward runs.")
        return
    res = run_lab(*lab_key)
    if res is None:
        st.error("No data could be loaded for these symbols.")
        return
    t = res.table
    base = t[t["kind"] == "baseline"].iloc[0]
    c = st.columns(4)
    c[0].metric("Experiments (trials)", res.n_trials, help="Used as the trial count for the Deflated Sharpe Ratio")
    c[1].metric("All-features AUC", fmt_num(base["auc"], 3),
                delta=f"90% CI {base['ci_low'] + 0.5:.3f}–{base['ci_high'] + 0.5:.3f}", delta_color="off", delta_arrow="off")
    helpful = t[(t["kind"] == "without") & (t["ci_high"] < 0)]["family"].tolist()
    c[2].metric("Families that add information", len(helpful), delta=", ".join(helpful)[:60] or "none proven",
                delta_color="off", delta_arrow="off")
    c[3].metric("All-features Sharpe (after costs)", fmt_num(base["sharpe"]), delta=f"DSR {fmt_num(base['dsr'], 2)}",
                delta_color="off", delta_arrow="off")
    fig = research_chart(t, "without", "Remove one family → change in AUC (negative = that family helps)")
    if fig:
        st.plotly_chart(fig)
    fig = research_chart(t, "only", "One family alone → AUC above a coin flip (0.5)")
    if fig:
        st.plotly_chart(fig)
    st.dataframe(t[["experiment", "n_features", "auc", "delta_auc", "ci_low", "ci_high", "p_positive", "verdict",
                    "ic", "sharpe", "alpha_ann", "dsr", "n_trades"]].round(4), hide_index=True)
    st.download_button("Download results (CSV)", t.to_csv(index=False), "research_lab.csv", "text/csv")
    with st.expander("Which features belong to each family"):
        for fam, cols in res.families.items():
            st.markdown(f"**{fam}** ({len(cols)}): " + ", ".join(f"`{c}`" for c in cols))


def tab_track_record(uni: UniverseAnalysis, s: Settings):
    st.markdown("Every analysis records its forecasts. Once the horizon has passed they are graded against what "
                "actually happened — the only test no backtest can fake. Run the app (or `quantsignal scan`) "
                "daily to build the record.")
    cache = {sym: a.prices for sym, a in uni.analyses.items()}
    sc = score(s, lambda sym: cache[sym] if sym in cache else get_prices(sym, s))
    m = sc.metrics
    c = st.columns(5)
    c[0].metric("Graded forecasts", m.get("n", 0), delta=f"{len(sc.pending)} pending", delta_color="off", delta_arrow="off")
    c[1].metric("Live hit rate", fmt_pct(m.get("hit_rate"), False), help="Direction right (P>0.5 vs actual)")
    c[2].metric("Live AUC", fmt_num(m.get("auc"), 3), delta=f"backtest {fmt_num(m.get('backtest_auc'), 3)}",
                delta_color="off", delta_arrow="off")
    c[3].metric("BUY signals: avg return", fmt_pct(m.get("buy_avg_return")),
                delta=f"all forecasts {fmt_pct(m.get('all_avg_return'))}", delta_color="off", delta_arrow="off")
    c[4].metric("BUY hit rate", fmt_pct(m.get("buy_hit_rate"), False),
                delta=f"backtest {fmt_pct(m.get('backtest_precision'), False)}", delta_color="off", delta_arrow="off")
    for n in sc.notes:
        st.info(n)
    if m.get("n", 0) == 0:
        return
    if len(sc.reliability):
        st.plotly_chart(reliability_chart({"Live forecasts": sc.reliability}, "Live calibration"))
    st.dataframe(sc.per_symbol.round(4), hide_index=True)
    show = sc.matured.sort_values("as_of", ascending=False).head(100)
    st.dataframe(show[["as_of", "symbol", "prob_final", "recommendation", "tradable", "close", "resolved_on",
                       "fwd_return", "went_up"]], hide_index=True)


def tab_news(uni: UniverseAnalysis, s: Settings):
    sym = st.selectbox("Symbol", list(uni.analyses), key="newssym")
    a = uni.analyses[sym]
    if not a.news:
        st.info("No headlines available. Yahoo news/RSS may be unreachable; add Alpaca keys for full news history.")
        return
    fig = sentiment_chart(a.news, a.prices.index)
    if fig:
        st.plotly_chart(fig)
    st.dataframe(pd.DataFrame([{"published (UTC)": n.published.strftime("%Y-%m-%d %H:%M"), "score": round(n.score or 0, 2),
                                "relevance": round(n.relevance, 2), "headline": n.headline,
                                "events": ", ".join(n.tags), "source": n.source, "url": n.url}
                               for n in a.news[:200]]), hide_index=True,
                 column_config={"url": st.column_config.LinkColumn("link")})


def tab_trade(uni: UniverseAnalysis, s: Settings):
    live = False
    if s.broker == "alpaca" and s.live_trading_unlocked:
        live = st.toggle("LIVE trading (real money)", value=False)
    prices = {k: a.last_close for k, a in uni.analyses.items()}
    try:
        broker = make_broker(s, live=live, price_fn=lambda sym: prices.get(sym) or float("nan"))
    except BrokerError as exc:
        st.error(str(exc))
        return
    try:
        acct = broker.get_account()
        positions = broker.get_positions()
    except BrokerError as exc:
        st.error(str(exc))
        return
    mode = "LIVE — REAL MONEY" if live else "paper"
    c = st.columns(4)
    c[0].metric("Broker", broker.name, delta=mode, delta_color="inverse" if live else "off", delta_arrow="off")
    c[1].metric("Equity", f"${acct.equity:,.2f}",
                delta=fmt_pct(acct.equity / acct.last_equity - 1) if acct.last_equity else None)
    c[2].metric("Cash", f"${acct.cash:,.2f}")
    c[3].metric("Buying power", f"${acct.buying_power:,.2f}")
    if positions:
        st.dataframe(pd.DataFrame([{"symbol": p.symbol, "qty": p.qty, "avg price": p.avg_price,
                                    "price": p.current_price, "value": p.market_value,
                                    "P/L %": round(p.unrealized_pct * 100, 2)} for p in positions.values()]),
                     hide_index=True)
    trader = Trader(s, broker)
    if st.button("Plan orders from current signals", type="primary"):
        orders, *_ = trader.plan(uni)
        st.session_state["plan"] = orders
    orders = st.session_state.get("plan")
    if not orders:
        st.caption("Orders are planned from the analysis above with the same rules as the backtest.")
        return
    st.dataframe(pd.DataFrame([o.as_row() for o in orders]), hide_index=True)
    actionable = [o for o in orders if o.action in ("BUY", "SELL")]
    if not actionable:
        st.success("Nothing to do — no symbol passes every entry rule right now.")
        return
    confirm = st.checkbox(f"I reviewed these {len(actionable)} order(s)")
    typed = st.text_input("Type LIVE to confirm real-money orders") if live else "ok"
    if st.button("Send orders", disabled=not confirm or (live and typed != "LIVE")):
        trader.execute(orders, dry_run=False)
        trader.journal(CycleReport(pd.Timestamp.now(tz="UTC"), False, acct.equity, orders, True, []))
        for o in actionable:
            r = o.result
            (st.success if r and r.ok else st.error)(f"{o.action} {o.symbol}: {r.status if r else ''} {r.message if r else ''}")
        st.session_state.pop("plan", None)
    st.caption("Hands-free: `quantsignal trade SYMBOLS --broker alpaca --loop` places the daily orders before the "
               "open; `quantsignal watch SYMBOLS --broker alpaca` exits on severe news intraday and sends alerts. "
               "Or run both with `docker compose up -d`.")


def tab_method():
    path = Path(__file__).with_name("RESEARCH.md")
    st.markdown(path.read_text(encoding="utf-8") if path.is_file() else "See RESEARCH.md")


def main():
    s, syms, key = sidebar_settings()
    if not syms:
        st.info("Enter at least one symbol.")
        return
    run = st.sidebar.button("Run analysis", type="primary")
    if run or st.session_state.get("last_key") == (tuple(syms), key):
        st.session_state["last_key"] = (tuple(syms), key)
        try:
            uni = run_engine(tuple(syms), key)
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            return
    else:
        st.title("QuantSignal")
        st.markdown(
            "Forecasts whether a stock will be **higher in N trading days**, using technical, Fibonacci, "
            "quantitative, sequence (Markov / analog) and news-sentiment features, validated strictly "
            "out-of-sample. Only signals with a proven after-cost edge are tradable; orders go to a local paper "
            "account or Alpaca with bracket stop-losses.\n\nPick symbols and press **Run analysis**. "
            "No internet? choose **synthetic** data for an offline demo.")
        st.warning("No model can guarantee profits. Markets are close to efficient; expect small edges, "
                   "drawdowns, and periods where the model is wrong. Paper trade first.")
        return
    if not uni.analyses:
        st.error("No symbols could be analysed: " + "; ".join(f"{k}: {v}" for k, v in uni.errors.items()))
        return
    if s.data_source == "synthetic":
        st.warning("SYNTHETIC DATA — demonstrates the mechanics only; results say nothing about real markets.")
    tabs = st.tabs(["Scanner", "Symbol", "Backtest", "Research Lab", "Track record", "News", "Trade",
                    "Method & research"])
    with tabs[0]:
        tab_scanner(uni, s)
    with tabs[1]:
        tab_symbol(uni, s)
    with tabs[2]:
        tab_backtest(uni, s)
    with tabs[3]:
        tab_research(syms, s, key)
    with tabs[4]:
        tab_track_record(uni, s)
    with tabs[5]:
        tab_news(uni, s)
    with tabs[6]:
        tab_trade(uni, s)
    with tabs[7]:
        tab_method()


main()
