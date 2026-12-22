"""Tests for walk-forward out-of-sample validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradewind.analysis.correlation import PearsonCorrelation
from tradewind.errors import ValidationError
from tradewind.types import AlignedPair, TestResult, TimeSeries
from tradewind.validation.walk_forward import WalkForwardValidator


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


class TestWalkForward:
    """Walk-forward validator tests."""

    def test_walk_forward_robust_signal(self):
        """A strongly correlated pair should be identified as robust."""
        pair = make_pair(n=500, seed=42, correlation=0.7)
        test = PearsonCorrelation()
        result = test.run(pair)
        validator = WalkForwardValidator()
        vr = validator.validate(pair, test, result)
        assert vr.is_robust is True

    def test_walk_forward_no_signal(self):
        """Independent series should not be identified as robust."""
        pair = make_pair(n=500, seed=42, correlation=0.0)
        test = PearsonCorrelation()
        result = test.run(pair)
        validator = WalkForwardValidator()
        vr = validator.validate(pair, test, result)
        assert vr.is_robust is False

    def test_walk_forward_has_oos_results(self):
        """out_of_sample_results should be populated with TestResult instances."""
        pair = make_pair(n=500, seed=42, correlation=0.7)
        test = PearsonCorrelation()
        result = test.run(pair)
        validator = WalkForwardValidator()
        vr = validator.validate(pair, test, result)
        assert len(vr.out_of_sample_results) > 0
        for oos in vr.out_of_sample_results:
            assert isinstance(oos, TestResult)

    def test_walk_forward_too_few_observations(self):
        """A pair with too few observations should raise ValidationError."""
        pair = make_pair(n=50, seed=42, correlation=0.7)
        test = PearsonCorrelation()
        result = test.run(pair)
        validator = WalkForwardValidator()
        with pytest.raises(ValidationError):
            validator.validate(pair, test, result)
