"""Tests for tradewind.analysis.information module.

Covers MutualInformation and TransferEntropy using synthetic data with fixed
seeds. These tests use permutation p-values which are inherently stochastic,
so we use large sample sizes (n=500+) and strong signals, with wider
tolerance thresholds (p < 0.1 for "significant").
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradewind.analysis.information import MutualInformation, TransferEntropy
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
# MutualInformation
# ===================================================================


class TestMutualInfoDetectsDependence:
    def test_mutual_info_detects_dependence(self):
        """Strongly correlated series should have high MI and low p-value."""
        rng = np.random.default_rng(42)
        n = 800
        weather_vals = rng.standard_normal(n)
        # Very strong deterministic relationship plus tiny noise
        price_vals = 3.0 * weather_vals + 0.1 * rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = MutualInformation().run(pair, n_permutations=500)

        assert result.statistic > 0.0
        assert result.p_value < 0.1  # wider tolerance for permutation test


class TestMutualInfoIndependentSeries:
    def test_mutual_info_independent_series(self):
        """Independent series should have low MI and high p-value."""
        rng = np.random.default_rng(42)
        n = 800
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = MutualInformation().run(pair, n_permutations=500)

        # For independent data, p-value should not be very small
        assert result.p_value > 0.01


class TestMutualInfoReturnsValidResult:
    def test_mutual_info_returns_valid_result(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = MutualInformation().run(pair, n_permutations=200)

        assert result.test_name == "mutual_information"
        assert result.statistic >= 0.0  # MI is non-negative
        assert 0.0 <= result.p_value <= 1.0
        assert isinstance(result.confidence, Confidence)
        assert "n_bins" in result.details
        assert "n_permutations" in result.details


# ===================================================================
# TransferEntropy
# ===================================================================


class TestTransferEntropyDetectsFlow:
    def test_transfer_entropy_detects_flow(self):
        """When weather causes price (shifted), TE should be > 0 with low p."""
        rng = np.random.default_rng(42)
        n = 800
        weather_vals = rng.standard_normal(n)
        # price at time t is driven by weather at time t-1 with strong signal
        price_vals = rng.standard_normal(n) * 0.1
        price_vals[1:] += 3.0 * weather_vals[:-1]
        pair = make_pair(weather_vals, price_vals)

        result = TransferEntropy().run(pair, lag=1, n_permutations=500)

        assert result.statistic > 0.0
        assert result.p_value < 0.1  # wider tolerance for permutation test


class TestTransferEntropyReturnsValidResult:
    def test_transfer_entropy_returns_valid_result(self):
        rng = np.random.default_rng(42)
        n = 500
        weather_vals = rng.standard_normal(n)
        price_vals = rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = TransferEntropy().run(pair, lag=1, n_permutations=200)

        assert result.test_name == "transfer_entropy"
        assert result.statistic >= 0.0  # TE is non-negative
        assert 0.0 <= result.p_value <= 1.0
        assert isinstance(result.confidence, Confidence)
        assert result.optimal_lag is not None
        assert "lag" in result.details
        assert "n_bins" in result.details
