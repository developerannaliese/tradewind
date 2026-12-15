"""Tests for tradewind.analysis.correlation module.

Covers PearsonCorrelation, SpearmanCorrelation, and LaggedCrossCorrelation
using synthetic data with fixed seeds for full reproducibility.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradewind.analysis.correlation import (
    LaggedCrossCorrelation,
    PearsonCorrelation,
    SpearmanCorrelation,
)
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
# Pearson
# ===================================================================


class TestPearsonDetectsStrongCorrelation:
    def test_pearson_detects_strong_correlation(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        # price is strongly correlated with weather (r ~ 0.95)
        price_vals = 2.0 * weather_vals + 0.3 * rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = PearsonCorrelation().run(pair)

        assert result.statistic > 0.8
        assert result.confidence in (Confidence.HIGH, Confidence.MODERATE)


class TestPearsonDetectsNoCorrelation:
    def test_pearson_detects_no_correlation(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)  # independent
        pair = make_pair(weather_vals, price_vals)

        result = PearsonCorrelation().run(pair)

        assert result.confidence in (Confidence.LOW, Confidence.NONE)


class TestPearsonReturnsValidResult:
    def test_pearson_returns_valid_result(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = PearsonCorrelation().run(pair)

        assert result.test_name == "pearson"
        assert -1.0 <= result.statistic <= 1.0
        assert 0.0 <= result.p_value <= 1.0
        assert isinstance(result.confidence, Confidence)


# ===================================================================
# Spearman
# ===================================================================


class TestSpearmanDetectsMonotonic:
    def test_spearman_detects_monotonic(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        # Monotonic non-linear: price = exp(weather) + small noise
        price_vals = np.exp(weather_vals) + 0.1 * rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = SpearmanCorrelation().run(pair)

        assert result.statistic > 0.8
        assert result.p_value < 0.05


class TestSpearmanReturnsValidResult:
    def test_spearman_returns_valid_result(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = SpearmanCorrelation().run(pair)

        assert result.test_name == "spearman"
        assert -1.0 <= result.statistic <= 1.0
        assert 0.0 <= result.p_value <= 1.0
        assert isinstance(result.confidence, Confidence)


# ===================================================================
# LaggedCrossCorrelation
# ===================================================================


class TestLaggedXcorrFindsCorrectLag:
    def test_lagged_xcorr_finds_correct_lag(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        # price at time t is driven by weather at time t-5
        price_vals = rng.standard_normal(n) * 0.3
        price_vals[5:] += 2.0 * weather_vals[:-5]
        pair = make_pair(weather_vals, price_vals)

        result = LaggedCrossCorrelation().run(pair, max_lag=15)

        assert result.optimal_lag == 5


class TestLaggedXcorrDetailsContainsAllLags:
    def test_lagged_xcorr_details_contains_all_lags(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        max_lag = 10
        result = LaggedCrossCorrelation().run(pair, max_lag=max_lag)

        lag_corrs = result.details["lag_correlations"]
        lag_pvals = result.details["lag_pvalues"]
        # Should have entries for lags 0 through max_lag
        for lag in range(0, max_lag + 1):
            assert lag in lag_corrs
            assert lag in lag_pvals


class TestLaggedXcorrReturnsValidResult:
    def test_lagged_xcorr_returns_valid_result(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = LaggedCrossCorrelation().run(pair, max_lag=10)

        assert result.test_name == "lagged_cross_correlation"
        assert -1.0 <= result.statistic <= 1.0
        assert 0.0 <= result.p_value <= 1.0
        assert result.optimal_lag is not None
        assert isinstance(result.confidence, Confidence)
