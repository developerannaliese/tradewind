"""Tests that built-in sources satisfy the DataSource protocol."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tradewind.data.dataframe import DataFrameSource
from tradewind.data.prices import YahooFinanceSource
from tradewind.data.protocols import DataSource
from tradewind.data.weather import OpenMeteoSource


class TestProtocolCompliance:
    def test_openmeteo_satisfies_protocol(self):
        """OpenMeteoSource must be recognised as a DataSource."""
        source = OpenMeteoSource()
        assert isinstance(source, DataSource)

    def test_yahoo_satisfies_protocol(self):
        """YahooFinanceSource must be recognised as a DataSource."""
        source = YahooFinanceSource()
        assert isinstance(source, DataSource)

    def test_dataframe_satisfies_protocol(self):
        """DataFrameSource must be recognised as a DataSource."""
        idx = pd.date_range("2020-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {"col": np.random.default_rng(0).standard_normal(10)},
            index=idx,
        )
        source = DataFrameSource(df, name="test")
        assert isinstance(source, DataSource)
