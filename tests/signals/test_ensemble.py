"""Tests for ensemble signal scorer."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from tradewind.analysis.correlation import PearsonCorrelation
from tradewind.signals.ensemble import EnsembleScorer
from tradewind.types import (
    AlignedPair,
    Confidence,
    Signal,
    SignalDirection,
    TestResult,
    TimeSeries,
)


def make_pair(n=500, seed=42, correlation=0.5, lag=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    weather = rng.standard_normal(n)
    if lag > 0:
        price = np.roll(weather, lag) * correlation + rng.standard_normal(n) * (1 - abs(correlation))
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


class TestEnsemble:
    """EnsembleScorer tests."""

    def test_ensemble_fallback_to_zscore(self):
        """When no signal_lists are provided, ensemble should fall back to zscore."""
        pair = make_pair(n=500, seed=42, correlation=0.5)
        test = PearsonCorrelation()
        result = test.run(pair)
        scorer = EnsembleScorer()
        signals = scorer.generate(pair, [result])
        assert len(signals) > 0
        # Fallback signals come from zscore generator.
        assert all(s.source == "zscore" for s in signals)

    def test_ensemble_combines_signals(self):
        """When two signal lists are provided, ensemble should combine them."""
        pair = make_pair(n=500, seed=42, correlation=0.5)
        test = PearsonCorrelation()
        result = test.run(pair)

        ts1 = datetime(2020, 6, 1)
        ts2 = datetime(2020, 6, 2)
        ts3 = datetime(2020, 6, 3)

        list_a = [
            Signal(timestamp=ts1, direction=SignalDirection.LONG, strength=0.8, source="gen_a"),
            Signal(timestamp=ts2, direction=SignalDirection.SHORT, strength=0.6, source="gen_a"),
        ]
        list_b = [
            Signal(timestamp=ts1, direction=SignalDirection.LONG, strength=0.9, source="gen_b"),
            Signal(timestamp=ts3, direction=SignalDirection.LONG, strength=0.7, source="gen_b"),
        ]

        scorer = EnsembleScorer()
        signals = scorer.generate(
            pair, [result, result],
            signal_lists=[list_a, list_b],
        )

        assert len(signals) > 0
        assert all(s.source == "ensemble" for s in signals)
        # ts1 should appear with LONG (both agree).
        ts1_signals = [s for s in signals if s.timestamp == ts1]
        assert len(ts1_signals) == 1
        assert ts1_signals[0].direction == SignalDirection.LONG
