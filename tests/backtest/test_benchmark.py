"""Tests for tradewind.backtest.benchmark -- buy-and-hold and random baselines."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradewind.backtest.benchmark import buy_and_hold_return, random_signal_baseline
from tradewind.types import AlignedPair, TimeSeries


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pair(start_price: float, end_price: float, n_days: int = 100) -> AlignedPair:
    """Build a minimal AlignedPair with a linear price from start to end."""
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    rng = np.random.default_rng(0)

    weather_series = pd.Series(rng.standard_normal(n_days), index=dates, name="weather")
    price_values = np.linspace(start_price, end_price, n_days)
    price_series = pd.Series(price_values, index=dates, name="price")

    weather = TimeSeries(name="temp", series=weather_series, unit="degC", source="test")
    price = TimeSeries(name="commodity", series=price_series, unit="USD", source="test")

    return AlignedPair(
        weather=weather,
        price=price,
        frequency="D",
        overlap_start=date(2023, 1, 1),
        overlap_end=date(2023, 4, 10),
        n_observations=n_days,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBuyAndHoldReturn:
    def test_buy_and_hold_return(self):
        """Price from 100 to 150 gives buy-and-hold return of 0.5."""
        pair = _make_pair(100.0, 150.0)
        result = buy_and_hold_return(pair)
        assert result == pytest.approx(0.5)


class TestRandomSignalBaseline:
    def test_random_signal_baseline(self):
        """random_signal_baseline returns a dict with expected keys."""
        pair = _make_pair(100.0, 120.0)
        result = random_signal_baseline(pair, n_simulations=50, seed=42)

        expected_keys = {
            "median_return",
            "mean_return",
            "std_return",
            "percentile_5",
            "percentile_95",
        }
        assert set(result.keys()) == expected_keys

        # All values should be finite floats.
        for key in expected_keys:
            assert isinstance(result[key], float)
            assert np.isfinite(result[key])
