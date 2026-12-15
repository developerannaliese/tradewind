"""Tests for tradewind.analysis.causality module.

Covers GrangerCausality using synthetic data with fixed seeds.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradewind.analysis.causality import GrangerCausality
from tradewind.types import AlignedPair, Confidence, TimeSeries


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def make_pair(
    weather_vals: np.ndarray,
    price_vals: np.ndarray,
    start: str = "2020-01-01",
    freq: str = "D",
) -> AlignedPair:
    """Build an AlignedPair from raw arrays."""
    n = len(weather_vals)
    dates = pd.date_range(start, periods=n, freq=freq)
    weather = TimeSeries(
        name="weather", series=pd.Series(weather_vals, index=dates)
    )
    price = TimeSeries(
        name="price", series=pd.Series(price_vals, index=dates)
    )
    return AlignedPair(
        weather=weather,
        price=price,
        frequency=freq,
        overlap_start=dates[0].date(),
        overlap_end=dates[-1].date(),
        n_observations=n,
    )


# ===================================================================
# Tests
# ===================================================================


class TestGrangerDetectsCausalRelationship:
    def test_granger_detects_causal_relationship(self):
        """Weather at t predicts price at t+5: Granger should detect this."""
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        noise = rng.standard_normal(n) * 0.5
        price_vals = noise.copy()
        # Inject causal link: price depends on weather 5 steps back
        price_vals[5:] += 0.5 * weather_vals[:-5]
        pair = make_pair(weather_vals, price_vals)

        result = GrangerCausality().run(pair, max_lag=10)

        assert result.p_value < 0.05


class TestGrangerNoRelationship:
    def test_granger_no_relationship(self):
        """Independent series should not trigger Granger causality."""
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)  # fully independent
        pair = make_pair(weather_vals, price_vals)

        result = GrangerCausality().run(pair, max_lag=10)

        assert result.p_value > 0.05 or result.confidence in (
            Confidence.NONE,
            Confidence.LOW,
        )


class TestGrangerReturnsValidResult:
    def test_granger_returns_valid_result(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = GrangerCausality().run(pair, max_lag=10)

        assert result.test_name == "granger_causality"
        assert result.statistic >= 0.0
        assert 0.0 <= result.p_value <= 1.0
        assert isinstance(result.confidence, Confidence)


class TestGrangerOptimalLag:
    def test_granger_optimal_lag(self):
        """The optimal lag should be reported and fall within the tested range."""
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        noise = rng.standard_normal(n) * 0.5
        price_vals = noise.copy()
        price_vals[5:] += 0.5 * weather_vals[:-5]
        pair = make_pair(weather_vals, price_vals)

        result = GrangerCausality().run(pair, max_lag=10)

        assert result.optimal_lag is not None
        assert 1 <= result.optimal_lag <= 10
