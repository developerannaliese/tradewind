"""Benchmark strategies for comparing against weather-based signals.

The simplest question to answer: does the weather signal beat just buying
and holding? If not, the signal isn't useful.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from tradewind.types import AlignedPair, Signal, SignalDirection

logger = logging.getLogger(__name__)


def buy_and_hold_return(pair: AlignedPair) -> float:
    """Return from buying at the first price and holding to the last.

    Formula::

        buy_and_hold = price[-1] / price[0] - 1

    This is the simplest benchmark.  Any weather-based signal that cannot
    beat buy-and-hold over the same period adds no value.

    Args:
        pair: Aligned weather/price pair.  Only the price series is used.

    Returns:
        Buy-and-hold return as a decimal (e.g. 0.15 means 15%).
    """
    prices = pair.price.series
    return float(prices.iloc[-1] / prices.iloc[0] - 1)


def random_signal_baseline(
    pair: AlignedPair,
    n_simulations: int = 1000,
    seed: int = 42,
) -> dict:
    """Simulate random trading signals and return the distribution of outcomes.

    For each simulation, every day receives a uniformly random direction
    (LONG, SHORT, or FLAT).  The resulting position series is used to compute
    a total return in the same way the real backtest engine does.

    This answers the question: *"If signals were random, what would the return
    distribution look like?"*  A weather signal that cannot beat the median of
    this distribution has no demonstrable edge.

    Args:
        pair:           Aligned weather/price pair.
        n_simulations:  Number of random signal sets to generate.
        seed:           Random seed for reproducibility.

    Returns:
        Dictionary with keys:

        - ``median_return`` — Median total return across simulations.
        - ``mean_return``   — Mean total return across simulations.
        - ``std_return``    — Standard deviation of total returns.
        - ``percentile_5``  — 5th percentile total return.
        - ``percentile_95`` — 95th percentile total return.
    """
    # Avoid a circular import — engine imports metrics, benchmark imports
    # neither, but we need a lightweight simulation loop here rather than
    # importing the full engine.
    prices: pd.Series = pair.price.series
    price_returns: pd.Series = prices.pct_change().fillna(0.0)
    n_days = len(prices)

    rng = np.random.default_rng(seed)
    directions = np.array([1, -1, 0])  # LONG, SHORT, FLAT

    total_returns: list[float] = []

    for _ in range(n_simulations):
        random_positions = rng.choice(directions, size=n_days)
        daily_pnl = random_positions * price_returns.values
        equity = np.cumprod(1.0 + daily_pnl)
        sim_return = float(equity[-1] / equity[0] - 1) if len(equity) > 0 else 0.0
        total_returns.append(sim_return)

    returns_arr = np.array(total_returns)

    result = {
        "median_return": float(np.median(returns_arr)),
        "mean_return": float(np.mean(returns_arr)),
        "std_return": float(np.std(returns_arr)),
        "percentile_5": float(np.percentile(returns_arr, 5)),
        "percentile_95": float(np.percentile(returns_arr, 95)),
    }

    logger.info(
        "Random baseline (%d sims): median=%.4f, mean=%.4f, std=%.4f, "
        "p5=%.4f, p95=%.4f",
        n_simulations,
        result["median_return"],
        result["mean_return"],
        result["std_return"],
        result["percentile_5"],
        result["percentile_95"],
    )

    return result
