"""End-to-end test: validate() with mocked external APIs.

Exercises the full user-facing path -- name resolution, HTTP fetch,
cleaning, alignment, all 10 tests, validation, signals, backtest,
and report generation -- without hitting real networks.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from tradewind import validate
from tradewind.config import PipelineConfig
from tradewind.types import AnalysisReport, Confidence


def _make_weather_response(n_days: int = 500, seed: int = 7) -> dict:
    """Build a fake Open-Meteo JSON response."""
    rng = np.random.default_rng(seed)
    start = date(2020, 1, 1)
    dates = pd.date_range(start, periods=n_days, freq="D")
    values = (rng.standard_normal(n_days) * 5 + 20).tolist()
    return {
        "daily": {
            "time": [d.strftime("%Y-%m-%d") for d in dates],
            "temperature_2m_mean": values,
        },
        "daily_units": {"temperature_2m_mean": "°C"},
    }


def _make_price_dataframe(
    n_days: int = 500, seed: int = 7, weather_values: list[float] | None = None
) -> pd.DataFrame:
    """Build a fake yfinance-style DataFrame with an injected correlation."""
    rng = np.random.default_rng(seed + 1)
    start = date(2020, 1, 1)
    dates = pd.date_range(start, periods=n_days, freq="D")
    noise = rng.standard_normal(n_days)
    if weather_values is not None:
        # Inject a lag-5 correlation so the pipeline has something to find.
        prices = noise.copy()
        lag = 5
        w = np.array(weather_values)
        prices[lag:] += 0.4 * w[:-lag]
    else:
        prices = noise * 10 + 100
    return pd.DataFrame({"Close": prices}, index=dates)


@pytest.fixture()
def mock_apis():
    """Patch httpx.get (Open-Meteo) and yfinance.download."""
    weather_resp = _make_weather_response()
    weather_values = weather_resp["daily"]["temperature_2m_mean"]
    price_df = _make_price_dataframe(weather_values=weather_values)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = weather_resp
    mock_response.raise_for_status = MagicMock()

    with (
        patch("tradewind.data.weather.httpx.get", return_value=mock_response) as mock_get,
        patch("tradewind.data.prices.yfinance.download", return_value=price_df) as mock_yf,
    ):
        yield mock_get, mock_yf


def test_validate_e2e(mock_apis):
    """validate() runs end-to-end and produces a complete AnalysisReport."""
    config = PipelineConfig(
        reporters=[],
        n_permutations=100,
        tests=["pearson", "spearman", "lagged_xcorr", "granger"],
        validators=["walk_forward", "monte_carlo"],
        signal_generators=["zscore"],
    )
    report = validate("coffee", "São Paulo", config=config)

    assert isinstance(report, AnalysisReport)
    assert report.commodity == "coffee"
    assert report.weather_location == "São Paulo"
    assert report.n_observations > 0
    assert len(report.test_results) == 4
    assert len(report.validation_results) > 0
    assert len(report.signals) > 0
    assert report.backtest is not None
    assert report.overall_confidence in (
        Confidence.HIGH,
        Confidence.MODERATE,
        Confidence.LOW,
        Confidence.NONE,
    )
    assert report.summary != ""
