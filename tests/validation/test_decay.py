"""Tests for signal decay detection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tradewind.analysis.correlation import PearsonCorrelation
from tradewind.types import AlignedPair, TimeSeries, ValidationResult
from tradewind.validation.decay import SignalDecayDetector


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


class TestDecay:
    """Signal decay detector tests."""

    def test_decay_stable_signal(self):
        """A constant correlation across time should be marked as robust (not decaying)."""
        pair = make_pair(n=500, seed=42, correlation=0.5)
        test = PearsonCorrelation()
        result = test.run(pair)
        detector = SignalDecayDetector()
        vr = detector.validate(pair, test, result)
        assert vr.is_robust is True

    def test_decay_returns_valid_result(self):
        """ValidationResult should have slope in details."""
        pair = make_pair(n=500, seed=42, correlation=0.5)
        test = PearsonCorrelation()
        result = test.run(pair)
        detector = SignalDecayDetector()
        vr = detector.validate(pair, test, result)
        assert isinstance(vr, ValidationResult)
        assert vr.method == "signal_decay"
        assert "slope" in vr.details
