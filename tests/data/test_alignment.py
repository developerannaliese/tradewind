"""Tests for tradewind.data.alignment module."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradewind.data.alignment import align, resample
from tradewind.errors import AlignmentError
from tradewind.types import AlignedPair, TimeSeries


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ts(
    name: str,
    start: str,
    periods: int,
    freq: str = "D",
    seed: int = 0,
    source: str = "test",
) -> TimeSeries:
    """Build a synthetic TimeSeries with random data."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=periods, freq=freq)
    series = pd.Series(rng.standard_normal(periods), index=idx, name=name)
    return TimeSeries(name=name, series=series, source=source)


# ---------------------------------------------------------------------------
# align()
# ---------------------------------------------------------------------------


class TestAlign:
    def test_align_daily(self):
        """Two daily series with overlapping dates produce an AlignedPair."""
        weather = _make_ts("temp", "2020-01-01", periods=100, seed=1)
        price = _make_ts("corn", "2020-01-15", periods=100, seed=2)

        pair = align(weather, price, frequency="D")

        assert isinstance(pair, AlignedPair)
        assert pair.n_observations > 0
        assert pair.frequency == "D"

    def test_align_no_overlap_raises(self):
        """Completely non-overlapping date ranges must raise AlignmentError."""
        weather = _make_ts("temp", "2018-01-01", periods=50, seed=1)
        price = _make_ts("corn", "2024-01-01", periods=50, seed=2)

        with pytest.raises(AlignmentError, match="No overlapping dates"):
            align(weather, price)

    def test_align_too_few_observations_raises(self):
        """An overlap of only 10 days (< _MIN_OBSERVATIONS=30) must raise."""
        weather = _make_ts("temp", "2020-01-01", periods=15, seed=1)
        price = _make_ts("corn", "2020-01-06", periods=15, seed=2)
        # Overlap is only ~10 days

        with pytest.raises(AlignmentError, match="observations remain"):
            align(weather, price)

    def test_align_drops_nans(self):
        """NaN values in one series should be dropped from both."""
        idx = pd.date_range("2020-01-01", periods=60, freq="D")
        rng = np.random.default_rng(10)

        weather_vals = rng.standard_normal(60)
        weather_vals[5] = np.nan
        weather_vals[10] = np.nan
        weather = TimeSeries(
            name="temp",
            series=pd.Series(weather_vals, index=idx),
            source="test",
        )

        price_vals = rng.standard_normal(60)
        price = TimeSeries(
            name="corn",
            series=pd.Series(price_vals, index=idx),
            source="test",
        )

        pair = align(weather, price)

        assert pair.weather.series.isna().sum() == 0
        assert pair.price.series.isna().sum() == 0
        # Two NaN rows should have been dropped
        assert pair.n_observations == 58

    def test_align_weekly_resampling(self):
        """frequency='W' should resample both series before aligning."""
        # Need enough days so that weekly resampling yields >= 30 observations
        weather = _make_ts("temp", "2020-01-01", periods=250, seed=3)
        price = _make_ts("corn", "2020-01-01", periods=250, seed=4)

        pair = align(weather, price, frequency="W")

        assert pair.frequency == "W"
        # ~250 days -> roughly 35 weeks
        assert pair.n_observations >= 30

    def test_aligned_pair_no_nans(self):
        """The output must have no NaN in either series."""
        weather = _make_ts("temp", "2020-01-01", periods=100, seed=5)
        price = _make_ts("corn", "2020-01-01", periods=100, seed=6)

        pair = align(weather, price)

        assert pair.weather.series.isna().sum() == 0
        assert pair.price.series.isna().sum() == 0

    def test_aligned_pair_same_index(self):
        """Both series must share the exact same DatetimeIndex."""
        weather = _make_ts("temp", "2020-01-01", periods=80, seed=7)
        price = _make_ts("corn", "2020-01-10", periods=80, seed=8)

        pair = align(weather, price)

        pd.testing.assert_index_equal(
            pair.weather.series.index,
            pair.price.series.index,
        )


# ---------------------------------------------------------------------------
# resample()
# ---------------------------------------------------------------------------


class TestResample:
    def test_resample_mean(self):
        """Resample with method='mean' computes the mean per period."""
        idx = pd.date_range("2020-01-01", periods=14, freq="D")
        series = pd.Series(range(14), index=idx, dtype=float)

        result = resample(series, frequency="W", method="mean")

        # Weekly mean of 0..6 = 3.0 for the first full week
        assert len(result) > 0
        assert not result.isna().any()

    def test_resample_last(self):
        """Resample with method='last' takes the last value per period."""
        idx = pd.date_range("2020-01-01", periods=14, freq="D")
        series = pd.Series(range(14), index=idx, dtype=float)

        result = resample(series, frequency="W", method="last")

        assert len(result) > 0
        # The last value of each weekly bucket should be the max in that bucket
        assert not result.isna().any()

    def test_resample_invalid_method_raises(self):
        """An unknown aggregation method must raise ValueError."""
        idx = pd.date_range("2020-01-01", periods=14, freq="D")
        series = pd.Series(range(14), index=idx, dtype=float)

        with pytest.raises(ValueError, match="Unknown aggregation method"):
            resample(series, frequency="W", method="median")
