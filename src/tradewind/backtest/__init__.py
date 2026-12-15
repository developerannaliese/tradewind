"""Backtesting engine: trade simulation, metrics, benchmarks."""

from tradewind.backtest.benchmark import buy_and_hold_return, random_signal_baseline
from tradewind.backtest.engine import simulate
from tradewind.backtest.metrics import (
    calmar_ratio,
    max_drawdown,
    sharpe_ratio,
    total_return,
    win_rate,
)

__all__ = [
    "simulate",
    "buy_and_hold_return",
    "random_signal_baseline",
    "total_return",
    "sharpe_ratio",
    "max_drawdown",
    "win_rate",
    "calmar_ratio",
]
