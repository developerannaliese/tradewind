"""Monte Carlo permutation testing with block-preserved autocorrelation.

Shuffles weather data thousands of times while preserving temporal
structure via block permutation.  If the real signal ranks in the top
percentile of shuffled signals, it is not luck.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from tradewind.errors import ValidationError
from tradewind.types import (
    AlignedPair,
    TestResult,
    TimeSeries,
    ValidationResult,
    p_value_to_confidence,
)

logger = logging.getLogger(__name__)


class MonteCarloValidator:
    """Monte Carlo permutation testing.

    Shuffles weather data 10,000 times preserving autocorrelation. If the
    real signal ranks in the top 1% of shuffled signals, it's real -- not
    luck. Block permutation preserves the temporal structure that naive
    shuffling destroys.

    The procedure:
      1. Split the weather series into blocks of size ~sqrt(n).
      2. For each of ``n_permutations`` iterations, shuffle the block
         order (not individual values), reconstruct a permuted weather
         series, and run the statistical test.
      3. The permutation p-value is the fraction of permuted test
         statistics that are >= the real statistic.

    Parameters (via ``**kwargs``)
    -----------------------------
    n_permutations : int
        Number of permutation iterations (default 10000).
    significance_level : float
        Threshold for robustness (default 0.05).
    """

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Short identifier for this validator."""
        return "monte_carlo_permutation"

    @property
    def description(self) -> str:
        """One-line description of this validator."""
        return (
            "Block-permutation test: shuffles weather data preserving "
            "autocorrelation to estimate the probability of observing "
            "the test statistic by chance."
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _block_permute(
        series: pd.Series,
        block_size: int,
        rng: np.random.Generator,
    ) -> pd.Series:
        """Permute *series* by shuffling contiguous blocks.

        Parameters
        ----------
        series:
            The original time series values.
        block_size:
            Number of observations per block.
        rng:
            NumPy random generator for reproducibility.

        Returns
        -------
        pd.Series with the same index but block-shuffled values.
        """
        values = series.values.copy()
        n = len(values)

        # Build block indices.
        block_starts = list(range(0, n, block_size))
        rng.shuffle(block_starts)

        permuted = np.empty_like(values)
        dest = 0
        for start in block_starts:
            end = min(start + block_size, n)
            chunk = values[start:end]
            permuted[dest : dest + len(chunk)] = chunk
            dest += len(chunk)

        return pd.Series(permuted, index=series.index, name=series.name)

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def validate(
        self,
        pair: AlignedPair,
        test: object,
        result: TestResult,
        **kwargs: object,
    ) -> ValidationResult:
        """Run Monte Carlo permutation validation.

        Parameters
        ----------
        pair:
            Aligned weather-price data.
        test:
            A statistical test exposing a ``run(pair, **kwargs)`` method.
        result:
            The in-sample TestResult to validate.
        **kwargs:
            ``n_permutations`` (int, default 10000),
            ``significance_level`` (float, default 0.05),
            ``random_seed`` (int | None, default None).

        Returns
        -------
        ValidationResult
            ``is_robust`` is True when the permutation rank is below
            the significance level.
        """
        n_permutations: int = int(
            kwargs.get("n_permutations", 10_000)  # type: ignore[arg-type]
        )
        significance_level: float = float(
            kwargs.get("significance_level", 0.05)  # type: ignore[arg-type]
        )
        random_seed = kwargs.get("random_seed", None)
        rng = np.random.default_rng(
            int(random_seed) if random_seed is not None else None  # type: ignore[arg-type]
        )

        n = pair.n_observations
        block_size = max(2, int(math.sqrt(n)))

        real_statistic = abs(result.statistic)
        permuted_statistics: list[float] = []
        n_failures = 0

        logger.info(
            "Monte Carlo: running %d block-permutations (block_size=%d)",
            n_permutations,
            block_size,
        )

        for i in range(n_permutations):
            permuted_weather = self._block_permute(
                pair.weather.series, block_size, rng
            )

            perm_pair = AlignedPair(
                weather=TimeSeries(
                    name=pair.weather.name,
                    series=permuted_weather,
                    unit=pair.weather.unit,
                    source=pair.weather.source,
                    metadata=pair.weather.metadata,
                ),
                price=TimeSeries(
                    name=pair.price.name,
                    series=pair.price.series,
                    unit=pair.price.unit,
                    source=pair.price.source,
                    metadata=pair.price.metadata,
                ),
                frequency=pair.frequency,
                overlap_start=pair.overlap_start,
                overlap_end=pair.overlap_end,
                n_observations=pair.n_observations,
            )

            try:
                perm_result: TestResult = test.run(perm_pair, **kwargs)  # type: ignore[union-attr]
                permuted_statistics.append(abs(perm_result.statistic))
            except Exception as exc:
                logger.debug(
                    "Monte Carlo permutation %d failed: %s", i, exc
                )
                # Exclude failed permutations from the null distribution
                # rather than inserting 0.0, which would bias the rank
                # downward and make signals appear more robust than they are.
                n_failures += 1

        if n_failures > 0:
            logger.info(
                "Monte Carlo: %d/%d permutations failed and were excluded",
                n_failures,
                n_permutations,
            )

        # Permutation rank: fraction of permuted statistics >= real statistic.
        if not permuted_statistics:
            # All permutations failed -- cannot compute a meaningful rank.
            permutation_rank = 1.0
        else:
            perm_array = np.array(permuted_statistics)
            permutation_rank = float(np.mean(perm_array >= real_statistic))
        is_robust = permutation_rank < significance_level

        # Distribution percentiles for diagnostics.
        if permuted_statistics:
            perm_array = np.array(permuted_statistics)
            percentiles = {
                f"p{p}": float(np.percentile(perm_array, p))
                for p in [5, 25, 50, 75, 90, 95, 99]
            }
        else:
            percentiles = {}

        logger.info(
            "Monte Carlo: real_stat=%.4f, permutation_rank=%.4f, robust=%s",
            real_statistic,
            permutation_rank,
            is_robust,
        )

        return ValidationResult(
            method=self.name,
            is_robust=is_robust,
            original_result=result,
            corrected_p_value=permutation_rank,
            permutation_rank=permutation_rank,
            details={
                "n_permutations": n_permutations,
                "n_successful": len(permuted_statistics),
                "n_failures": n_failures,
                "block_size": block_size,
                "real_statistic": real_statistic,
                "significance_level": significance_level,
                "distribution_percentiles": percentiles,
            },
        )
