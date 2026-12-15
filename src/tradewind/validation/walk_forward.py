"""Walk-forward out-of-sample validation.

Splits aligned data into expanding windows and tests each out-of-sample
fold independently.  If a signal only shows up in one time period, it's
overfit -- walk-forward reveals whether it generalises across time.
"""
from __future__ import annotations

import logging
from datetime import date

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

_MIN_OBSERVATIONS = 100


class WalkForwardValidator:
    """Walk-forward out-of-sample validation.

    If a signal only works in one time period, it's overfit. Walk-forward
    tests whether the signal persists across multiple non-overlapping
    periods.

    The procedure splits the data into *n_windows* expanding windows.  For
    window *i* the model is "trained" on data[0:split_i] and "tested" on
    data[split_i:split_{i+1}].  The statistical test is run on each test
    window.  The signal is considered robust only when at least half the
    out-of-sample windows show significance at the requested level.

    Parameters (via ``**kwargs``)
    -----------------------------
    n_windows : int
        Number of expanding windows (default 5).
    significance_level : float
        P-value threshold for a window to count as significant (default 0.05).
    """

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Short identifier for this validator."""
        return "walk_forward"

    @property
    def description(self) -> str:
        """One-line description of this validator."""
        return (
            "Expanding-window out-of-sample test: checks whether the "
            "signal persists across multiple non-overlapping time periods."
        )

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
        """Run walk-forward validation.

        Parameters
        ----------
        pair:
            Aligned weather-price data.
        test:
            A statistical test exposing a ``run(pair, **kwargs)`` method.
        result:
            The in-sample TestResult to validate.
        **kwargs:
            ``n_windows`` (int, default 5) and
            ``significance_level`` (float, default 0.05).

        Returns
        -------
        ValidationResult
            ``is_robust`` is True when at least half the windows are
            significant.

        Raises
        ------
        ValidationError
            If the pair has fewer than 100 observations.
        """
        n_windows: int = int(kwargs.get("n_windows", 5))  # type: ignore[arg-type]
        significance_level: float = float(
            kwargs.get("significance_level", 0.05)  # type: ignore[arg-type]
        )

        if pair.n_observations < _MIN_OBSERVATIONS:
            raise ValidationError(
                f"Walk-forward validation requires at least {_MIN_OBSERVATIONS} "
                f"observations, got {pair.n_observations}."
            )

        # Build evenly-spaced split points across the index.
        weather_series = pair.weather.series
        price_series = pair.price.series
        n = len(weather_series)
        splits = np.linspace(0, n, n_windows + 1, dtype=int)

        oos_results: list[TestResult] = []
        window_details: list[dict] = []

        for i in range(n_windows):
            test_start = int(splits[i])
            test_end = int(splits[i + 1])

            if test_end - test_start < 2:
                logger.warning(
                    "Walk-forward window %d has fewer than 2 observations, skipping.",
                    i,
                )
                continue

            # Slice the test window.
            w_slice = weather_series.iloc[test_start:test_end]
            p_slice = price_series.iloc[test_start:test_end]

            sub_pair = AlignedPair(
                weather=TimeSeries(
                    name=pair.weather.name,
                    series=w_slice,
                    unit=pair.weather.unit,
                    source=pair.weather.source,
                    metadata=pair.weather.metadata,
                ),
                price=TimeSeries(
                    name=pair.price.name,
                    series=p_slice,
                    unit=pair.price.unit,
                    source=pair.price.source,
                    metadata=pair.price.metadata,
                ),
                frequency=pair.frequency,
                overlap_start=w_slice.index[0].date()
                if isinstance(w_slice.index[0], pd.Timestamp)
                else w_slice.index[0],
                overlap_end=w_slice.index[-1].date()
                if isinstance(w_slice.index[-1], pd.Timestamp)
                else w_slice.index[-1],
                n_observations=len(w_slice),
            )

            try:
                window_result: TestResult = test.run(sub_pair, **kwargs)  # type: ignore[union-attr]
            except Exception as exc:
                logger.warning(
                    "Walk-forward window %d test failed: %s: %s",
                    i,
                    type(exc).__name__,
                    exc,
                )
                window_result = TestResult(
                    test_name=result.test_name,
                    statistic=0.0,
                    p_value=1.0,
                    confidence=p_value_to_confidence(1.0),
                    details={"error": f"{type(exc).__name__}: {exc}"},
                )

            oos_results.append(window_result)

            overlap_start = sub_pair.overlap_start
            overlap_end = sub_pair.overlap_end
            window_details.append(
                {
                    "window": i,
                    "start": str(overlap_start),
                    "end": str(overlap_end),
                    "n_observations": len(w_slice),
                    "p_value": window_result.p_value,
                    "statistic": window_result.statistic,
                    "significant": window_result.p_value < significance_level,
                }
            )

        n_significant = sum(
            1 for wr in oos_results if wr.p_value < significance_level
        )
        is_robust = n_significant >= len(oos_results) / 2

        logger.info(
            "Walk-forward: %d / %d windows significant (robust=%s)",
            n_significant,
            len(oos_results),
            is_robust,
        )

        return ValidationResult(
            method=self.name,
            is_robust=is_robust,
            original_result=result,
            out_of_sample_results=oos_results,
            details={
                "n_windows": n_windows,
                "significance_level": significance_level,
                "n_significant": n_significant,
                "windows": window_details,
            },
        )
