"""Tests for Monte Carlo permutation validation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tradewind.analysis.correlation import PearsonCorrelation
from tradewind.types import AlignedPair, TimeSeries, ValidationResult
from tradewind.validation.monte_carlo import MonteCarloValidator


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


class TestMonteCarlo:
    """Monte Carlo permutation validator tests."""

    def test_monte_carlo_real_signal(self):
        """A strong correlation should produce a small permutation rank."""
        pair = make_pair(n=500, seed=42, correlation=0.7)
        test = PearsonCorrelation()
        result = test.run(pair)
        validator = MonteCarloValidator()
        vr = validator.validate(
            pair, test, result,
            n_permutations=200, random_seed=42,
        )
        assert vr.permutation_rank is not None
        assert vr.permutation_rank < 0.1

    def test_monte_carlo_no_signal(self):
        """Independent series should produce a large permutation rank."""
        pair = make_pair(n=500, seed=42, correlation=0.0)
        test = PearsonCorrelation()
        result = test.run(pair)
        validator = MonteCarloValidator()
        vr = validator.validate(
            pair, test, result,
            n_permutations=200, random_seed=42,
        )
        assert vr.permutation_rank is not None
        assert vr.permutation_rank > 0.1

    def test_monte_carlo_returns_valid_result(self):
        """ValidationResult should have all fields populated."""
        pair = make_pair(n=500, seed=42, correlation=0.5)
        test = PearsonCorrelation()
        result = test.run(pair)
        validator = MonteCarloValidator()
        vr = validator.validate(
            pair, test, result,
            n_permutations=200, random_seed=42,
        )
        assert isinstance(vr, ValidationResult)
        assert vr.method == "monte_carlo_permutation"
        assert vr.original_result is result
        assert vr.permutation_rank is not None
        assert 0.0 <= vr.permutation_rank <= 1.0
        assert vr.corrected_p_value is not None
        assert "n_permutations" in vr.details
        assert "block_size" in vr.details
        assert "real_statistic" in vr.details
