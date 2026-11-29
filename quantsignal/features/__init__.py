"""Feature assembly. Every feature at row t is computable at the close of t."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .events import analyst_features, earnings_features
from .fibonacci import fibonacci_features
from .quant import market_features, quant_features
from .regime import regime_features
from .sentiment import daily_sentiment
from .sequences import sequence_features
from .technical import atr, technical_features

SENTIMENT_COLUMNS = ["sent_mean", "sent_min", "news_count", "sent_decay", "news_abn", "news_severe"]


def build_features(df: pd.DataFrame, horizon: int = 5, bench: pd.DataFrame | None = None,
                   news_items: list | None = None, earnings: pd.DataFrame | None = None,
                   include_sentiment: bool = True, analyst_actions: pd.DataFrame | None = None) -> pd.DataFrame:
    """Full feature matrix for one symbol (index = trading dates)."""
    a = atr(df, 14)
    parts = [
        technical_features(df),
        fibonacci_features(df, a),
        quant_features(df),
        sequence_features(df, horizon),
        regime_features(df["close"]),
        market_features(df, bench),
        earnings_features(df.index, earnings),
        analyst_features(df.index, analyst_actions),
    ]
    if include_sentiment:
        parts.append(daily_sentiment(news_items or [], df.index))
    feats = pd.concat(parts, axis=1)
    feats = feats.loc[:, ~feats.columns.duplicated()]
    feats = feats.replace([np.inf, -np.inf], np.nan).astype(float)
    return feats


__all__ = ["SENTIMENT_COLUMNS", "build_features"]
