"""Tests for tradewind.analysis.spectral module.

Covers SpectralAnalysis using synthetic data with fixed seeds.
SpectralAnalysis requires 256+ observations and uses permutation p-values.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradewind.analysis.spectral import SpectralAnalysis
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


class TestSpectralReturnsValidResult:
    def test_spectral_returns_valid_result(self):
        """Create two series with a shared periodic component and verify result."""
        rng = np.random.default_rng(42)
        n = 512
        t = np.arange(n, dtype=float)
        # Both series share a 30-day periodic component
        shared_signal = np.sin(2.0 * np.pi * t / 30.0)
        weather_vals = shared_signal + 0.5 * rng.standard_normal(n)
        price_vals = 0.8 * shared_signal + 0.5 * rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = SpectralAnalysis().run(pair, n_permutations=100)

        assert result.test_name == "spectral_analysis"
        assert 0.0 <= result.statistic <= 1.0  # coherence is in [0, 1]
        assert 0.0 <= result.p_value <= 1.0
        assert isinstance(result.confidence, Confidence)
        assert result.optimal_lag is not None  # period of max coherence


class TestSpectralDetailsHasFrequencies:
    def test_spectral_details_has_frequencies(self):
        """Verify details dict has 'frequencies' and 'coherence' lists."""
        rng = np.random.default_rng(42)
        n = 512
        t = np.arange(n, dtype=float)
        shared_signal = np.sin(2.0 * np.pi * t / 30.0)
        weather_vals = shared_signal + 0.5 * rng.standard_normal(n)
        price_vals = 0.8 * shared_signal + 0.5 * rng.standard_normal(n)
        pair = make_pair(weather_vals, price_vals)

        result = SpectralAnalysis().run(pair, n_permutations=100)

        assert "frequencies" in result.details
        assert "coherence" in result.details
        assert len(result.details["frequencies"]) > 0
        assert len(result.details["coherence"]) > 0
        assert len(result.details["frequencies"]) == len(
            result.details["coherence"]
        )
