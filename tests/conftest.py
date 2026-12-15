"""Shared test fixtures for the tradewind test suite."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradewind.types import AlignedPair, TimeSeries


@pytest.fixture()
def synthetic_series():
    """Return a factory that builds correlated weather/price Series.

    The factory signature is ``(n_days=500, seed=0)`` and returns a tuple
    ``(weather, price)`` where *price* has an injected correlation with
    *weather* at lag 5 (~0.5 correlation) so tests can verify detection.
    """

    def _factory(n_days: int = 500, seed: int = 0) -> tuple[pd.Series, pd.Series]:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2020-01-01", periods=n_days, freq="D")

        weather = pd.Series(rng.standard_normal(n_days), index=dates, name="weather")

        # Build price with an injected lag-5 correlation (~0.5 weight).
        noise = rng.standard_normal(n_days)
        price_values = noise.copy()
        lag = 5
        price_values[lag:] += 0.5 * weather.values[:-lag]
        price = pd.Series(price_values, index=dates, name="price")

        return weather, price

    return _factory


@pytest.fixture()
def sample_timeseries():
    """Return a TimeSeries instance with 100 days of random data."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=100, freq="D")
    series = pd.Series(rng.standard_normal(100), index=dates, name="sample")
    return TimeSeries(
        name="sample",
        series=series,
        unit="degC",
        source="test",
    )


@pytest.fixture()
def sample_aligned_pair():
    """Return an AlignedPair with 200 days of synthetic data."""
    rng = np.random.default_rng(99)
    dates = pd.date_range("2021-06-01", periods=200, freq="D")

    weather_series = pd.Series(rng.standard_normal(200), index=dates, name="temp")
    price_series = pd.Series(rng.standard_normal(200) * 10 + 100, index=dates, name="corn")

    weather = TimeSeries(name="temperature", series=weather_series, unit="degC", source="test")
    price = TimeSeries(name="corn_price", series=price_series, unit="USD/bushel", source="test")

    return AlignedPair(
        weather=weather,
        price=price,
        frequency="D",
        overlap_start=date(2021, 6, 1),
        overlap_end=date(2021, 12, 17),
        n_observations=200,
    )
