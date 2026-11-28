"""QuantSignal: research-driven stock direction forecasting and order execution.

Pipeline: prices + news + earnings → causal features (technical, Fibonacci,
quantitative, sequence/Markov, sentiment) → gradient-boosted ensemble trained
with purged walk-forward validation → cost-aware backtest and skill gate →
risk-managed orders through a local paper broker or Alpaca.
"""
from .config import Settings

__all__ = ["Settings"]
__version__ = "1.0.0"
