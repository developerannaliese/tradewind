"""Tests for the Pipeline runner using synthetic DataFrames (no real API calls)."""

import numpy as np
import pandas as pd
import pytest

from tradewind.config import PipelineConfig
from tradewind.pipeline.runner import Pipeline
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


@pytest.fixture()
def fast_config():
    """PipelineConfig with no reporters and fast permutations."""
    return PipelineConfig(reporters=[], n_permutations=100)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_run_from_dataframes(synthetic_data, fast_config):
    """Pipeline.run_from_dataframes returns an AnalysisReport with test_results."""
    weather_df, price_df = synthetic_data
    report = Pipeline().run_from_dataframes(
        weather_df=weather_df,
        price_df=price_df,
        weather_column="temperature",
        price_column="close",
        config=fast_config,
    )
    assert isinstance(report, AnalysisReport)
    assert len(report.test_results) > 0


def test_run_from_dataframes_has_validation(synthetic_data, fast_config):
    """validation_results is populated after a full pipeline run."""
    weather_df, price_df = synthetic_data
    report = Pipeline().run_from_dataframes(
        weather_df=weather_df,
        price_df=price_df,
        weather_column="temperature",
        price_column="close",
        config=fast_config,
    )
    assert len(report.validation_results) > 0


def test_run_from_dataframes_has_signals(synthetic_data, fast_config):
    """signals list is not empty after a full pipeline run."""
    weather_df, price_df = synthetic_data
    report = Pipeline().run_from_dataframes(
        weather_df=weather_df,
        price_df=price_df,
        weather_column="temperature",
        price_column="close",
        config=fast_config,
    )
    assert len(report.signals) > 0


def test_run_from_dataframes_has_backtest(synthetic_data, fast_config):
    """backtest is not None when run_backtest is True (default)."""
    weather_df, price_df = synthetic_data
    report = Pipeline().run_from_dataframes(
        weather_df=weather_df,
        price_df=price_df,
        weather_column="temperature",
        price_column="close",
        config=fast_config,
    )
    assert report.backtest is not None


def test_run_from_dataframes_overall_confidence(synthetic_data, fast_config):
    """overall_confidence is set after the pipeline run."""
    weather_df, price_df = synthetic_data
    report = Pipeline().run_from_dataframes(
        weather_df=weather_df,
        price_df=price_df,
        weather_column="temperature",
        price_column="close",
        config=fast_config,
    )
    from tradewind.types import Confidence

    assert report.overall_confidence in (
        Confidence.HIGH,
        Confidence.MODERATE,
        Confidence.LOW,
        Confidence.NONE,
    )


def test_run_from_dataframes_no_backtest(synthetic_data):
    """backtest is None when run_backtest=False."""
    weather_df, price_df = synthetic_data
    config = PipelineConfig(reporters=[], n_permutations=100, run_backtest=False)
    report = Pipeline().run_from_dataframes(
        weather_df=weather_df,
        price_df=price_df,
        weather_column="temperature",
        price_column="close",
        config=config,
    )
    assert report.backtest is None


def test_run_from_dataframes_specific_tests(synthetic_data):
    """Only the requested tests appear when config.tests is set."""
    weather_df, price_df = synthetic_data
    config = PipelineConfig(
        reporters=[],
        n_permutations=100,
        tests=["pearson", "spearman"],
    )
    report = Pipeline().run_from_dataframes(
        weather_df=weather_df,
        price_df=price_df,
        weather_column="temperature",
        price_column="close",
        config=config,
    )
    test_names = {tr.test_name for tr in report.test_results}
    assert test_names == {"pearson", "spearman"}
