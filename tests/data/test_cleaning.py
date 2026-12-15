"""Tests for tradewind.data.cleaning module."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradewind.data.cleaning import clean_series, clip_outliers, interpolate_nans


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _daily_index(n: int, start: str = "2020-01-01") -> pd.DatetimeIndex:
    """Create a DatetimeIndex of *n* consecutive days."""
    return pd.date_range(start, periods=n, freq="D")


# ---------------------------------------------------------------------------
# interpolate_nans
# ---------------------------------------------------------------------------


class TestInterpolateNans:
    def test_interpolate_nans_fills_small_gaps(self):
        """A 3-day NaN gap (within default max_gap=5) should be filled."""
        idx = _daily_index(20)
        rng = np.random.default_rng(42)
        values = rng.standard_normal(20)
        # Inject a 3-day NaN gap at positions 5, 6, 7
        values[5] = np.nan
        values[6] = np.nan
        values[7] = np.nan
        series = pd.Series(values, index=idx)

        result = interpolate_nans(series, max_gap=5)

        assert result.isna().sum() == 0
        # The filled values should lie between the neighbouring real values
        assert result.iloc[5] != 0  # not trivially zero-filled

    def test_interpolate_nans_leaves_large_gaps(self):
        """A 10-day NaN gap exceeding max_gap=5 should remain NaN."""
        idx = _daily_index(30)
        rng = np.random.default_rng(99)
        values = rng.standard_normal(30)
        # Inject a 10-day NaN gap at positions 10..19
        for i in range(10, 20):
            values[i] = np.nan
        series = pd.Series(values, index=idx)

        result = interpolate_nans(series, max_gap=5)

        # All 10 NaNs should still be present
        assert result.iloc[10:20].isna().sum() == 10

    def test_interpolate_nans_no_mutation(self):
        """The original series must not be modified in place."""
        idx = _daily_index(10)
        values = [1.0, 2.0, np.nan, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        series = pd.Series(values, index=idx)
        original_nans = series.isna().sum()

        _ = interpolate_nans(series, max_gap=5)

        assert series.isna().sum() == original_nans


# ---------------------------------------------------------------------------
# clip_outliers
# ---------------------------------------------------------------------------


class TestClipOutliers:
    def test_clip_outliers_clips_extreme_values(self):
        """A value 10 std devs from the mean should be clipped."""
        rng = np.random.default_rng(7)
        idx = _daily_index(50)
        values = rng.standard_normal(50)
        # Inject an extreme outlier
        values[25] = values.mean() + 10 * values.std()
        series = pd.Series(values, index=idx)

        result = clip_outliers(series, n_sigma=4.0)

        # The extreme value should be pulled closer to the mean
        assert result.iloc[25] < series.iloc[25]

    def test_clip_outliers_preserves_normal_values(self):
        """Values within the sigma band should not be changed."""
        rng = np.random.default_rng(12)
        idx = _daily_index(50)
        # Small-variance data -- everything well within 4 sigma
        values = rng.standard_normal(50) * 0.1
        series = pd.Series(values, index=idx)

        result = clip_outliers(series, n_sigma=4.0)

        pd.testing.assert_series_equal(result, series)

    def test_clip_outliers_no_mutation(self):
        """The original series must not be modified in place."""
        rng = np.random.default_rng(55)
        idx = _daily_index(50)
        values = rng.standard_normal(50)
        values[0] = 999.0  # extreme outlier
        series = pd.Series(values, index=idx)
        original_value = series.iloc[0]

        _ = clip_outliers(series, n_sigma=4.0)

        assert series.iloc[0] == original_value


# ---------------------------------------------------------------------------
# clean_series
# ---------------------------------------------------------------------------


class TestCleanSeries:
    def test_clean_series_runs_both(self):
        """With both interpolation and clipping enabled the result should be clean."""
        rng = np.random.default_rng(1)
        idx = _daily_index(60)
        values = rng.standard_normal(60)
        # Compute stats before injecting NaN or outlier
        mean = np.nanmean(values)
        std = np.nanstd(values)
        # Inject outlier first (before NaN so stats are valid)
        values[30] = mean + 15 * std
        # Then inject NaN gap
        values[10] = np.nan
        values[11] = np.nan
        series = pd.Series(values, index=idx)

        result = clean_series(series, interpolate=True, clip=True, max_gap=5, n_sigma=4.0)

        # NaN gap should be filled
        assert result.isna().sum() == 0
        # Outlier should be clipped (smaller than original)
        assert result.iloc[30] < series.iloc[30]

    def test_clean_series_interpolate_only(self):
        """With clip=False, only interpolation should run."""
        rng = np.random.default_rng(2)
        idx = _daily_index(60)
        values = rng.standard_normal(60)
        # Compute stats and inject outlier before NaN so the value is real
        extreme_val = float(np.nanmean(values) + 15 * np.nanstd(values))
        values[30] = extreme_val
        values[5] = np.nan
        values[6] = np.nan
        series = pd.Series(values, index=idx)

        result = clean_series(series, interpolate=True, clip=False, max_gap=5)

        # NaNs should be filled
        assert result.isna().sum() == 0
        # Outlier should NOT be clipped
        assert result.iloc[30] == extreme_val

    def test_clean_series_clip_only(self):
        """With interpolate=False, only clipping should run."""
        rng = np.random.default_rng(3)
        idx = _daily_index(60)
        values = rng.standard_normal(60)
        # Compute stats and inject outlier before NaN
        mean = np.nanmean(values)
        std = np.nanstd(values)
        values[30] = mean + 15 * std
        original_outlier = values[30]
        values[5] = np.nan
        values[6] = np.nan
        series = pd.Series(values, index=idx)

        result = clean_series(series, interpolate=False, clip=True, n_sigma=4.0)

        # NaNs should still be present (no interpolation)
        assert pd.isna(result.iloc[5])
        assert pd.isna(result.iloc[6])
        # Outlier should be clipped
        assert result.iloc[30] < original_outlier
