"""Tests for the PipelineBuilder with synthetic DataFrames."""

import numpy as np
import pandas as pd
import pytest

from tradewind.pipeline.builder import PipelineBuilder
from tradewind.types import AnalysisReport


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def synthetic_data():
    """Create correlated weather and price DataFrames for testing."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2019-01-01", periods=500, freq="D")
    weather_vals = rng.standard_normal(500)
    price_vals = weather_vals * 0.5 + rng.standard_normal(500) * 0.5

    weather_df = pd.DataFrame({"temperature": weather_vals}, index=dates)
    price_df = pd.DataFrame({"close": price_vals}, index=dates)
    return weather_df, price_df


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_builder_with_dataframes(synthetic_data):
    """PipelineBuilder with DataFrames produces an AnalysisReport."""
    weather_df, price_df = synthetic_data
    report = (
        PipelineBuilder()
        .with_weather_dataframe(weather_df, "temperature")
        .with_price_dataframe(price_df, "close")
        .permutations(100)
        .format("terminal")  # won't actually print since we override reporters below
        .run()
    )
    # Builder uses default reporters; just check we got a report back.
    assert isinstance(report, AnalysisReport)
    assert len(report.test_results) > 0


def test_builder_method_chaining():
    """All builder setter methods return self for fluent chaining."""
    builder = PipelineBuilder()

    # Each method should return the same builder instance.
    rng = np.random.default_rng(42)
    dates = pd.date_range("2019-01-01", periods=10, freq="D")
    df = pd.DataFrame({"x": rng.standard_normal(10)}, index=dates)

    assert builder.with_weather("openmeteo", "Chicago", "temperature_2m_mean") is builder
    assert builder.with_prices("yahoo", "corn") is builder
    assert builder.with_weather_dataframe(df, "x") is builder
    assert builder.with_price_dataframe(df, "x") is builder
    assert builder.add_test("pearson") is builder
    assert builder.add_validator("monte_carlo") is builder
    assert builder.add_signal_generator("zscore") is builder
    assert builder.skip_backtest() is builder
    assert builder.format("json") is builder
    assert builder.date_range(dates[0].date(), dates[-1].date()) is builder
    assert builder.frequency("W") is builder
    assert builder.max_lag(10) is builder
    assert builder.permutations(100) is builder
