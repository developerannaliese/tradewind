"""Tests for tradewind.types — enums, frozen dataclasses, and p_value_to_confidence."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from tradewind.types import (
    AlignedPair,
    AnalysisReport,
    BacktestResult,
    Confidence,
    Signal,
    SignalDirection,
    TestResult,
    TimeSeries,
    ValidationResult,
    p_value_to_confidence,
)


# ---------------------------------------------------------------------------
# Enum value tests
# ---------------------------------------------------------------------------


class TestConfidenceEnum:
    def test_confidence_enum_values(self):
        assert Confidence.HIGH.value == "high"
        assert Confidence.MODERATE.value == "moderate"
        assert Confidence.LOW.value == "low"
        assert Confidence.NONE.value == "none"
        assert len(Confidence) == 4


class TestSignalDirectionEnum:
    def test_signal_direction_enum_values(self):
        assert SignalDirection.LONG.value == "long"
        assert SignalDirection.SHORT.value == "short"
        assert SignalDirection.FLAT.value == "flat"
        assert len(SignalDirection) == 3


# ---------------------------------------------------------------------------
# Frozen-ness tests
# ---------------------------------------------------------------------------


def _make_series(n: int = 10) -> pd.Series:
    """Helper: build a small pd.Series with DatetimeIndex."""
    return pd.Series(
        range(n),
        index=pd.date_range("2023-01-01", periods=n, freq="D"),
    )


def _make_timeseries() -> TimeSeries:
    return TimeSeries(name="x", series=_make_series(), unit="mm", source="test")


def _make_test_result() -> TestResult:
    return TestResult(
        test_name="dummy",
        statistic=1.23,
        p_value=0.04,
        confidence=Confidence.MODERATE,
    )


class TestFrozenDataclasses:
    def test_timeseries_is_frozen(self):
        ts = _make_timeseries()
        with pytest.raises(AttributeError):
            ts.name = "changed"

    def test_aligned_pair_is_frozen(self, sample_aligned_pair):
        with pytest.raises(AttributeError):
            sample_aligned_pair.frequency = "W"

    def test_test_result_is_frozen(self):
        tr = _make_test_result()
        with pytest.raises(AttributeError):
            tr.p_value = 0.99

    def test_validation_result_is_frozen(self):
        vr = ValidationResult(
            method="permutation_test",
            is_robust=True,
            original_result=_make_test_result(),
        )
        with pytest.raises(AttributeError):
            vr.is_robust = False

    def test_signal_is_frozen(self):
        sig = Signal(
            timestamp=datetime(2024, 1, 1),
            direction=SignalDirection.LONG,
            strength=0.8,
            source="test",
        )
        with pytest.raises(AttributeError):
            sig.strength = 0.0

    def test_backtest_result_is_frozen(self):
        br = BacktestResult(
            total_return=0.15,
            sharpe_ratio=1.2,
            max_drawdown=0.10,
            win_rate=0.55,
            n_trades=50,
            benchmark_return=0.08,
            equity_curve=_make_series(),
            trades=pd.DataFrame(),
        )
        with pytest.raises(AttributeError):
            br.total_return = 999.0

    def test_analysis_report_is_mutable(self):
        report = AnalysisReport(
            commodity="corn",
            weather_location="Des Moines, USA",
            weather_variable="precipitation_sum",
            date_range=(date(2020, 1, 1), date(2023, 12, 31)),
            n_observations=1000,
        )
        # AnalysisReport is the exception: it CAN be mutated.
        report.summary = "Updated summary"
        assert report.summary == "Updated summary"

        report.overall_confidence = Confidence.HIGH
        assert report.overall_confidence is Confidence.HIGH


# ---------------------------------------------------------------------------
# p_value_to_confidence tests
# ---------------------------------------------------------------------------


class TestPValueToConfidence:
    def test_p_value_to_confidence_high(self):
        assert p_value_to_confidence(0.005, effect_size=0.5) is Confidence.HIGH

    def test_p_value_to_confidence_high_no_effect(self):
        # effect_size=None waives the effect-size gate.
        assert p_value_to_confidence(0.005, effect_size=None) is Confidence.HIGH

    def test_p_value_to_confidence_moderate_low_effect(self):
        # p is very low but effect too small for HIGH -> MODERATE.
        assert p_value_to_confidence(0.005, effect_size=0.1) is Confidence.MODERATE

    def test_p_value_to_confidence_moderate(self):
        assert p_value_to_confidence(0.03) is Confidence.MODERATE

    def test_p_value_to_confidence_low(self):
        assert p_value_to_confidence(0.07) is Confidence.LOW

    def test_p_value_to_confidence_none(self):
        assert p_value_to_confidence(0.5) is Confidence.NONE


# ---------------------------------------------------------------------------
# Default field tests
# ---------------------------------------------------------------------------


class TestDefaultFields:
    def test_test_result_default_details(self):
        tr = _make_test_result()
        assert tr.details == {}

    def test_test_result_default_optional_fields(self):
        tr = _make_test_result()
        assert tr.effect_size is None
        assert tr.optimal_lag is None
