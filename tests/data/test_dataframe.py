"""Tests for tradewind.data.dataframe module."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradewind.data.dataframe import DataFrameSource
from tradewind.errors import DataError
from tradewind.types import TimeSeries


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_df(seed: int = 0) -> pd.DataFrame:
    """Return a small DataFrame with a DatetimeIndex and two columns."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=50, freq="D")
    return pd.DataFrame(
        {"temperature": rng.standard_normal(50), "pressure": rng.standard_normal(50)},
        index=idx,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDataFrameSource:
    def test_dataframe_source_fetch(self):
        """Fetching an existing column should return a TimeSeries."""
        df = _sample_df()
        source = DataFrameSource(df, name="weather")

        ts = source.fetch("temperature")

        assert isinstance(ts, TimeSeries)
        assert ts.name == "temperature"
        assert len(ts.series) == 50

    def test_dataframe_source_supports(self):
        """supports() returns True for existing columns, False for missing."""
        df = _sample_df()
        source = DataFrameSource(df, name="weather")

        assert source.supports("temperature") is True
        assert source.supports("pressure") is True
        assert source.supports("humidity") is False

    def test_dataframe_source_missing_column_raises(self):
        """Fetching a non-existent column must raise DataError."""
        df = _sample_df()
        source = DataFrameSource(df, name="weather")

        with pytest.raises(DataError, match="Column.*not found"):
            source.fetch("humidity")

    def test_dataframe_source_bad_index_raises(self):
        """A DataFrame without a DatetimeIndex must raise DataError on init."""
        df = pd.DataFrame({"a": [1, 2, 3]})  # default RangeIndex

        with pytest.raises(DataError, match="DatetimeIndex"):
            DataFrameSource(df)

    def test_dataframe_source_date_slicing(self):
        """fetch() with start_date and end_date should slice correctly."""
        df = _sample_df()
        source = DataFrameSource(df, name="weather")

        ts = source.fetch("temperature", start_date="2020-01-10", end_date="2020-01-20")

        assert ts.series.index.min() >= pd.Timestamp("2020-01-10")
        assert ts.series.index.max() <= pd.Timestamp("2020-01-20")
        assert len(ts.series) == 11  # Jan 10 through Jan 20 inclusive

    def test_dataframe_source_name(self):
        """The name property should return the given name."""
        df = _sample_df()
        source = DataFrameSource(df, name="my_custom_source")

        assert source.name == "my_custom_source"
