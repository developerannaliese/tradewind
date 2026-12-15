"""Writing a custom statistical test plugin.

tradewind's plugin system lets you add your own tests, data sources,
validators, and signal generators without modifying the core code.

This example shows how to write a simple custom test and register it.
"""
from __future__ import annotations
import numpy as np
from scipy import stats

from tradewind.types import AlignedPair, TestResult, p_value_to_confidence
from tradewind.analysis import tests  # the registry


class RollingCorrelation:
    """Test whether the rolling correlation between weather and price is significant.

    Instead of computing a single correlation over the entire period,
    this test computes correlations over rolling windows and tests
    whether the MEAN rolling correlation is significantly different from zero.
    """

    @property
    def name(self) -> str:
        return "rolling_corr"

    @property
    def description(self) -> str:
        return "Tests significance of mean rolling correlation across time windows."

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        window = int(kwargs.get("window", 90))
        weather = pair.weather.series.values
        price = pair.price.series.values

        # Compute rolling correlations
        correlations = []
        for i in range(len(weather) - window):
            r, _ = stats.pearsonr(weather[i:i + window], price[i:i + window])
            correlations.append(r)

        correlations = np.array(correlations)
        mean_corr = float(np.mean(correlations))

        # Test if mean correlation is significantly different from 0
        t_stat, p_value = stats.ttest_1samp(correlations, 0.0)

        return TestResult(
            test_name=self.name,
            statistic=mean_corr,
            p_value=float(p_value),
            confidence=p_value_to_confidence(float(p_value), abs(mean_corr)),
            effect_size=abs(mean_corr),
            details={
                "window": window,
                "n_windows": len(correlations),
                "mean_correlation": mean_corr,
                "std_correlation": float(np.std(correlations)),
            },
        )

    def minimum_observations(self) -> int:
        return 120


# Register it!
tests.register("rolling_corr", RollingCorrelation())

# Now it's available in the pipeline
print("Registered tests:", list(tests.list_all().keys()))
print("Custom test registered successfully!")

# To make this available system-wide via entry points, add to your pyproject.toml:
# [project.entry-points."tradewind.tests"]
# rolling_corr = "my_package:RollingCorrelation"
