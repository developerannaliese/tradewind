"""Tests for tradewind.analysis.regression module.

Covers LinearRegression and MultipleRegression using synthetic data
with fixed seeds for reproducibility.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradewind.analysis.regression import LinearRegression, MultipleRegression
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
# LinearRegression
# ===================================================================


class TestLinearRegressionSignificant:
    def test_linear_regression_significant(self):
        """y = 2*x + noise should give significant F-test and R-squared > 0."""
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = 2.0 * weather_vals + rng.standard_normal(n) * 0.5
        pair = make_pair(weather_vals, price_vals)

        result = LinearRegression().run(pair)

        assert result.p_value < 0.05
        assert result.effect_size is not None
        assert result.effect_size > 0.0  # R-squared
        assert result.details["r_squared"] > 0.0


class TestLinearRegressionNoRelationship:
    def test_linear_regression_no_relationship(self):
        """Independent series should give low R-squared."""
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = LinearRegression().run(pair)

        assert result.effect_size is not None
        assert result.effect_size < 0.05  # R-squared should be near zero


class TestLinearRegressionReturnsValidResult:
    def test_linear_regression_returns_valid_result(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = 2.0 * weather_vals + rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = LinearRegression().run(pair)

        assert result.test_name == "linear_regression"
        assert result.statistic >= 0.0  # F-statistic
        assert 0.0 <= result.p_value <= 1.0
        assert isinstance(result.confidence, Confidence)
        assert "coefficients" in result.details
        assert "r_squared" in result.details
        assert "const" in result.details["coefficients"]
        assert "weather" in result.details["coefficients"]


# ===================================================================
# MultipleRegression
# ===================================================================


class TestMultipleRegressionReturnsValidResult:
    def test_multiple_regression_returns_valid_result(self):
        """MultipleRegression with no additional series acts like simple OLS."""
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = 2.0 * weather_vals + rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = MultipleRegression().run(pair)

        assert result.test_name == "multiple_regression"
        assert result.statistic >= 0.0  # F-statistic
        assert 0.0 <= result.p_value <= 1.0
        assert isinstance(result.confidence, Confidence)
        assert "coefficients" in result.details
        assert "r_squared" in result.details
        assert "n_predictors" in result.details
