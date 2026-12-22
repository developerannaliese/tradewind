"""Protocol definition for tradewind statistical tests.

Any class satisfying this protocol can be registered and used in the pipeline.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from tradewind.types import AlignedPair, TestResult


@runtime_checkable
class StatisticalTest(Protocol):
    """A statistical test evaluating the relationship between weather and price.

    Each test takes an AlignedPair and returns a TestResult summarizing
    the evidence for (or against) a predictive relationship.
    """

    @property
    def name(self) -> str:
        """Short identifier for this test (e.g. 'pearson', 'granger')."""
        ...

    @property
    def description(self) -> str:
        """One-line human-readable description of what this test measures."""
        ...

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Run the test on an aligned weather-price pair.

        Parameters
        ----------
        pair: The aligned data to test.
        **kwargs: Test-specific parameters (e.g. max_lag).

        Returns
        -------
        TestResult with statistic, p_value, confidence, and optional details.
        """
        ...

    def minimum_observations(self, **kwargs: object) -> int:
        """Minimum data points needed for this test to be valid."""
        ...
