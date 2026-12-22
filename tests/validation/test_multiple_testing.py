"""Tests for multiple hypothesis testing correction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tradewind.types import (
    AlignedPair,
    Confidence,
    TestResult,
    TimeSeries,
    ValidationResult,
)
from tradewind.validation.multiple_testing import MultipleTestingCorrector


def make_pair(n=500, seed=42, correlation=0.5, lag=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    weather = rng.standard_normal(n)
    if lag > 0:
        noise = rng.standard_normal(n) * (1 - abs(correlation))
        price = np.roll(weather, lag) * correlation + noise
        price[:lag] = rng.standard_normal(lag)
    else:
        price = weather * correlation + rng.standard_normal(n) * (1 - abs(correlation))
    w_ts = TimeSeries(name="weather", series=pd.Series(weather, index=dates))
    p_ts = TimeSeries(name="price", series=pd.Series(price, index=dates))
    return AlignedPair(
        weather=w_ts, price=p_ts, frequency="D",
        overlap_start=dates[0].date(), overlap_end=dates[-1].date(),
        n_observations=n,
    )


def _make_test_result(test_name: str, p_value: float) -> TestResult:
    """Create a minimal TestResult for multiple-testing tests."""
    return TestResult(
        test_name=test_name,
        statistic=1.0,
        p_value=p_value,
        confidence=Confidence.MODERATE,
    )


class TestMultipleTesting:
    """Multiple testing corrector tests."""

    def test_multiple_testing_corrects(self):
        """Corrected p-values should be larger than original raw p-values."""
        pair = make_pair(n=500, seed=42)
        corrector = MultipleTestingCorrector()

        results = [
            _make_test_result("test_a", 0.01),
            _make_test_result("test_b", 0.03),
            _make_test_result("test_c", 0.04),
        ]

        vr = corrector.validate(
            pair, None, results[0], results=results,
        )
        assert vr.corrected_p_value is not None
        assert vr.corrected_p_value >= results[0].p_value

    def test_multiple_testing_single_result(self):
        """A single result with no family should not crash."""
        pair = make_pair(n=500, seed=42)
        corrector = MultipleTestingCorrector()
        single = _make_test_result("only_test", 0.03)

        vr = corrector.validate(pair, None, single)
        assert isinstance(vr, ValidationResult)
        assert vr.corrected_p_value is not None

    def test_multiple_testing_details(self):
        """Details should contain bonferroni and fdr correction info."""
        pair = make_pair(n=500, seed=42)
        corrector = MultipleTestingCorrector()

        results = [
            _make_test_result("test_a", 0.01),
            _make_test_result("test_b", 0.03),
            _make_test_result("test_c", 0.04),
        ]

        vr = corrector.validate(
            pair, None, results[0], results=results,
        )
        assert "bonferroni_corrected_p_values" in vr.details
        assert "fdr_corrected_p_values" in vr.details
