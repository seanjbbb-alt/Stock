"""Central configuration.

Every knob lives here so the backtest and the live trader use the *same*
rules. Values can be overridden with environment variables (prefix ``QS_``)
or a ``.env`` file in the working directory.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

LIVE_TRADING_PASSPHRASE = "I_ACCEPT_THE_RISK"


def load_dotenv(path: str | os.PathLike = ".env") -> None:
    """Minimal .env loader (no extra dependency). Existing env vars win."""
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if value[:1] in {'"', "'"} and value[1:].find(value[0]) >= 0:
            value = value[1:1 + value[1:].find(value[0])]  # quoted: keep as-is
        else:
            value = value.split(" #", 1)[0].split("\t#", 1)[0].strip()  # inline comment
        if value:
            os.environ.setdefault(key, value)


def save_env(updates: dict[str, str], path: str | os.PathLike = ".env") -> Path:
    """Create or update KEY=value lines in a .env file (other lines are kept)
    and apply them to the running process. Used by the dashboard's account
    panel; the file is readable only by the current user."""
    p = Path(path)
    lines = p.read_text().splitlines() if p.is_file() else []
    out, done = [], set()

    def fmt(k: str, v: str) -> str:
        v = str(v)
        return f'{k}="{v}"' if any(ch in v for ch in " #'") else f"{k}={v}"

    for line in lines:
        s = line.strip()
        key = s.split("=", 1)[0].removeprefix("export ").strip() if "=" in s and not s.startswith("#") else None
        if key in updates:
            out.append(fmt(key, updates[key]))
            done.add(key)
        else:
            out.append(line)
    out += [fmt(k, v) for k, v in updates.items() if k not in done]
    p.write_text("\n".join(out) + "\n")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    for k, v in updates.items():
        os.environ[k] = str(v)
    return p


def _coerce(value: str, target_type: type, current):
    if target_type is bool or isinstance(current, bool):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    if isinstance(current, int) and not isinstance(current, bool):
        return int(float(value))
    if isinstance(current, float):
        return float(value)
    if isinstance(current, Path):
        return Path(value).expanduser()
    return value


@dataclass
class Settings:
    # ------------------------------------------------------------------ data
    start: str = "2015-01-01"
    benchmark: str = "SPY"
    data_source: str = "auto"  # auto | yahoo | alpaca | csv | synthetic
    csv_dir: Path = Path("data")
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".quantsignal")
    cache_hours: float = 6.0
    synthetic_signal: float = 0.35  # planted momentum in synthetic demo data (0 = random walk)

    # ------------------------------------------------------- labels & model
    horizon: int = 5  # predict direction over the next N trading days
    label_method: str = "fixed_horizon"  # fixed_horizon | triple_barrier
    label_threshold: float = 0.0
    label_target: str = "absolute"  # absolute: P(stock up) | excess: P(stock beats the benchmark)
    n_splits: int = 6  # walk-forward folds
    min_train_days: int = 504  # ~2 years before the first out-of-sample fold
    random_state: int = 7
    calibrate: bool = True  # Platt-calibrate probabilities on out-of-sample predictions

    # -------------------------------------------------------- signal → size
    p_enter: float = 0.55  # open a long when P(up) >= this
    p_exit: float = 0.50  # close the long when P(up) < this (hysteresis)
    p_full: float = 0.65  # full conviction at this probability
    vol_target: float = 0.20  # annualised volatility target per position sleeve
    max_leverage: float = 1.0
    kelly_fraction: float = 0.25  # fractional Kelly cap

    # ------------------------------------------------------------------ risk
    max_position_pct: float = 0.10  # of equity per symbol
    max_gross_exposure: float = 0.90  # of equity across all symbols
    daily_loss_limit_pct: float = 0.03  # kill-switch vs. yesterday's equity
    max_orders_per_cycle: int = 10
    stop_atr_mult: float = 2.0
    take_profit_atr_mult: float = 3.0
    earnings_blackout_days: int = 2  # no new entries this close to earnings
    use_bracket_orders: bool = True

    # ----------------------------------------------------- "skill gate"
    # The trader refuses to open positions in a symbol unless the model has
    # demonstrated an out-of-sample edge on it *after costs*.
    min_oos_auc: float = 0.52
    min_oos_sharpe: float = 0.30
    min_oos_trades: int = 8
    min_alpha_t: float = 1.65  # model-level: portfolio timing alpha must be significant (one-sided 95%)
    require_auc_ci: bool = True  # model-level: bootstrap 90% CI of AUC must exclude 0.5
    n_trials: int = 1  # strategies/parameter sets you tried (for Deflated Sharpe)

    # ----------------------------------------------------------------- costs
    cost_bps: float = 1.0  # fees per side, basis points
    slippage_bps: float = 5.0  # per side

    # ------------------------------------------------------------------ news
    news_overlay_weight: float = 0.5  # log-odds shift per unit of sentiment
    news_lookback_days: int = 3
    news_veto_score: float = -0.6
    min_sentiment_coverage: float = 0.3  # share of training rows with news
    sentiment_backend: str = "lexicon"  # lexicon | finbert
    lm_dictionary_path: str = ""  # optional full Loughran-McDonald CSV

    # ---------------------------------------------------------------- broker
    broker: str = "local"  # local | alpaca
    alpaca_key_id: str = ""
    alpaca_secret_key: str = ""
    alpaca_paper: bool = True
    alpaca_data_feed: str = "iex"
    enable_live_trading: str = ""  # must equal LIVE_TRADING_PASSPHRASE
    local_starting_cash: float = 100_000.0

    # ----------------------------------------------------- alerts & monitor
    notify_webhook_url: str = ""  # Slack / Discord / generic JSON webhook
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    monitor_interval_sec: int = 120
    monitor_alert_score: float = 0.5  # |sentiment| that triggers an alert
    monitor_entry_score: float = 0.6  # positive event strength to consider an entry

    @classmethod
    def from_env(cls, dotenv: str | os.PathLike | None = ".env", **overrides) -> "Settings":
        if dotenv:
            load_dotenv(dotenv)
        s = cls()
        for f in fields(cls):
            env_name = f"QS_{f.name.upper()}"
            if env_name in os.environ:
                setattr(s, f.name, _coerce(os.environ[env_name], f.type, getattr(s, f.name)))
        # Alpaca's own conventional variable names.
        s.alpaca_key_id = os.environ.get("APCA_API_KEY_ID", s.alpaca_key_id)
        s.alpaca_secret_key = os.environ.get("APCA_API_SECRET_KEY", s.alpaca_secret_key)
        base_url = os.environ.get("APCA_API_BASE_URL", "")
        if base_url:
            s.alpaca_paper = "paper" in base_url
        return replace(s, **overrides) if overrides else s

    # --------------------------------------------------------------- helpers
    @property
    def has_alpaca_keys(self) -> bool:
        return bool(self.alpaca_key_id and self.alpaca_secret_key)

    @property
    def live_trading_unlocked(self) -> bool:
        return self.enable_live_trading == LIVE_TRADING_PASSPHRASE

    @property
    def round_trip_cost(self) -> float:
        return 2 * (self.cost_bps + self.slippage_bps) / 1e4

    @property
    def one_way_cost(self) -> float:
        return (self.cost_bps + self.slippage_bps) / 1e4

    def ensure_cache_dir(self) -> Path:
        self.cache_dir = Path(self.cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir
