"""Tests for z-score signal generator."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tradewind.analysis.correlation import PearsonCorrelation
from tradewind.signals.zscore import ZScoreGenerator
from tradewind.types import (
    AlignedPair,
    Confidence,
    SignalDirection,
    TestResult,
    TimeSeries,
)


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


class TestZScore:
    """ZScoreGenerator tests."""

    def test_zscore_generates_signals(self):
        """Should produce at least one signal from a 500-observation pair."""
        pair = make_pair(n=500, seed=42, correlation=0.5)
        test = PearsonCorrelation()
        result = test.run(pair)
        gen = ZScoreGenerator()
        signals = gen.generate(pair, [result])
        assert len(signals) > 0

    def test_zscore_signal_directions(self):
        """Signals should contain LONG and/or SHORT (not all FLAT)."""
        pair = make_pair(n=500, seed=42, correlation=0.5)
        test = PearsonCorrelation()
        result = test.run(pair)
        gen = ZScoreGenerator()
        signals = gen.generate(pair, [result])
        directions = {s.direction for s in signals}
        # ZScoreGenerator only emits LONG or SHORT (never FLAT), so at
        # least one non-FLAT direction must be present.
        assert directions & {SignalDirection.LONG, SignalDirection.SHORT}

    def test_zscore_strength_range(self):
        """All signal strengths should be in [0, 1]."""
        pair = make_pair(n=500, seed=42, correlation=0.5)
        test = PearsonCorrelation()
        result = test.run(pair)
        gen = ZScoreGenerator()
        signals = gen.generate(pair, [result])
        for s in signals:
            assert 0.0 <= s.strength <= 1.0

    def test_zscore_respects_negative_correlation(self):
        """When the test statistic is negative, directions should flip."""
        pair = make_pair(n=500, seed=42, correlation=0.5)
        test = PearsonCorrelation()
        positive_result = test.run(pair)

        # Create a negative-statistic result to trigger the flip.
        negative_result = TestResult(
            test_name="pearson",
            statistic=-0.5,
            p_value=0.001,
            confidence=Confidence.HIGH,
            effect_size=0.5,
        )

        gen = ZScoreGenerator()
        signals_positive = gen.generate(pair, [positive_result])
        signals_negative = gen.generate(pair, [negative_result])

        # With the same weather data, positive and negative test results
        # should produce opposite directions for the same z-score extremes.
        pos_dirs = [s.direction for s in signals_positive]
        neg_dirs = [s.direction for s in signals_negative]

        # Check that at least one direction is flipped.
        # Signals at the same index should have opposite directions.
        assert len(signals_positive) == len(signals_negative)
        flipped = sum(
            1 for p, n in zip(pos_dirs, neg_dirs, strict=False) if p != n
        )
        assert flipped == len(pos_dirs)
