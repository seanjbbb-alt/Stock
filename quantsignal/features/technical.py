"""Classic technical features, all scale-free and strictly causal (value at
date t uses only data up to and including the close of t).

Evidence notes (see RESEARCH.md): momentum over 3–12 months
(Jegadeesh & Titman 1993; Moskowitz, Ooi & Pedersen 2012), short-term
reversal over ~1 week–1 month (Lehmann 1990; Jegadeesh 1990), and nearness
to the 52-week high (George & Hwang 2004) have the strongest support. RSI,
MACD, Bollinger etc. are weak on their own but useful as conditioning
inputs to a non-linear model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.where(loss != 0, 100.0)
    return out.where(gain.notna())


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(),
                      (df["low"] - prev_close).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / tr
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def technical_features(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
    logc = np.log(c)
    f = pd.DataFrame(index=df.index)

    # Momentum / reversal at multiple horizons (log returns).
    for n in (1, 2, 3, 5, 10, 21, 63, 126, 252):
        f[f"ret_{n}"] = logc - logc.shift(n)
    f["mom_12_1"] = logc.shift(21) - logc.shift(252)  # skip last month (reversal)
    f["mom_6_1"] = logc.shift(21) - logc.shift(126)

    f["rsi_14"] = rsi(c, 14)
    f["rsi_2"] = rsi(c, 2)  # Connors-style short-term mean reversion

    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c

    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    band = (4 * sd20).replace(0, np.nan)
    f["bb_pctb"] = (c - (sma20 - 2 * sd20)) / band
    f["bb_width"] = band / sma20

    ll14, hh14 = l.rolling(14).min(), h.rolling(14).max()
    f["stoch_k"] = (c - ll14) / (hh14 - ll14).replace(0, np.nan)

    a = atr(df, 14)
    f["atr_pct"] = a / c
    f["adx_14"] = adx(df, 14)

    for n in (20, 50, 200):
        f[f"dist_sma_{n}"] = c / c.rolling(n).mean() - 1
    f["golden_cross"] = (c.rolling(50).mean() > c.rolling(200).mean()).astype(float)
    f.loc[c.rolling(200).count() < 200, "golden_cross"] = np.nan

    f["dist_52w_high"] = c / h.rolling(252, min_periods=126).max() - 1
    f["dist_52w_low"] = c / l.rolling(252, min_periods=126).min() - 1

    logv = np.log1p(v)
    f["vol_z_20"] = (logv - logv.rolling(20).mean()) / logv.rolling(20).std().replace(0, np.nan)
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    f["obv_slope_20"] = (obv - obv.shift(20)) / (v.rolling(20).mean() * 20).replace(0, np.nan)

    f["gap"] = np.log(o / c.shift(1))
    f["range_pct"] = (h - l) / c
    f["close_loc"] = (c - l) / (h - l).replace(0, np.nan)  # where in the bar it closed
    return f
