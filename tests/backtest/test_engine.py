"""Tests for tradewind.backtest.engine -- walk-forward trade simulation."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from tradewind.backtest.engine import simulate
from tradewind.types import (
    AlignedPair,
    BacktestResult,
    Signal,
    SignalDirection,
    TimeSeries,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_N_DAYS = 60


def _make_uptrending_pair() -> AlignedPair:
    """Build a synthetic AlignedPair with a simple uptrend in the price series."""
    dates = pd.date_range("2023-01-01", periods=_N_DAYS, freq="D")
    rng = np.random.default_rng(7)

    weather_values = rng.standard_normal(_N_DAYS)
    weather_series = pd.Series(weather_values, index=dates, name="weather")

    # Uptrending price: start at 100, drift up ~0.5% per day + small noise.
    price_values = 100.0 * np.cumprod(1 + 0.005 + rng.normal(0, 0.005, _N_DAYS))
    price_series = pd.Series(price_values, index=dates, name="price")

    weather = TimeSeries(name="temp", series=weather_series, unit="degC", source="test")
    price = TimeSeries(name="commodity", series=price_series, unit="USD", source="test")

    return AlignedPair(
        weather=weather,
        price=price,
        frequency="D",
        overlap_start=date(2023, 1, 1),
        overlap_end=date(2023, 3, 1),
        n_observations=_N_DAYS,
    )


def _make_long_signals(pair: AlignedPair) -> list[Signal]:
    """Generate LONG signals on even days and FLAT on odd days."""
    dates = pair.price.series.index
    signals: list[Signal] = []
    for i, dt in enumerate(dates):
        direction = SignalDirection.LONG if i % 2 == 0 else SignalDirection.FLAT
        signals.append(
            Signal(
                timestamp=dt,
                direction=direction,
                strength=0.8,
                source="test",
            )
        )
    return signals


def _make_flat_signals(pair: AlignedPair) -> list[Signal]:
    """Generate all-FLAT signals."""
    return [
        Signal(
            timestamp=dt,
            direction=SignalDirection.FLAT,
            strength=0.0,
            source="test",
        )
        for dt in pair.price.series.index
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSimulate:
    def test_simulate_produces_backtest_result(self):
        """simulate() with signals and pair returns a BacktestResult."""
        pair = _make_uptrending_pair()
        signals = _make_long_signals(pair)
        result = simulate(pair, signals)
        assert isinstance(result, BacktestResult)

    def test_simulate_equity_curve_starts_near_one(self):
        """The equity curve should start near 1.0 (slightly below due to entry costs)."""
        pair = _make_uptrending_pair()
        signals = _make_long_signals(pair)
        result = simulate(pair, signals)
        assert result.equity_curve.iloc[0] == pytest.approx(1.0, abs=0.01)

    def test_simulate_all_flat_signals(self):
        """All-FLAT signals produce 0 trades and 0 total return."""
        pair = _make_uptrending_pair()
        signals = _make_flat_signals(pair)
        result = simulate(pair, signals)
        assert result.n_trades == 0
        assert result.total_return == pytest.approx(0.0)

    def test_simulate_has_trades(self):
        """Non-flat signals produce trades with the expected columns."""
        pair = _make_uptrending_pair()
        signals = _make_long_signals(pair)
        result = simulate(pair, signals)
        assert result.n_trades > 0
        expected_cols = {
            "entry_date",
            "exit_date",
            "direction",
            "entry_price",
            "exit_price",
            "pnl",
            "return_pct",
            "cost",
        }
        assert set(result.trades.columns) == expected_cols
