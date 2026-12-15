"""Signal decay detection via rolling-window trend analysis.

Markets adapt.  If a weather signal was strong a decade ago but weak now,
the edge has been arbitraged away.  This module measures whether the test
statistic is declining over time and estimates the half-life of the signal.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
from scipy.stats import linregress

from tradewind.errors import ValidationError
from tradewind.types import (
    AlignedPair,
    TestResult,
    TimeSeries,
    ValidationResult,
    p_value_to_confidence,
)

logger = logging.getLogger(__name__)


class SignalDecayDetector:
    """Signal decay detection.

    Markets adapt. If a weather signal was strong 10 years ago but weak
    now, the edge has been arbitraged away. This detector measures whether
    the signal strength is declining over time.

    The procedure:
      1. Split the data into overlapping rolling windows.
      2. Run the statistical test on each window.
      3. Fit a linear trend to the absolute test statistic over time.
      4. If the slope is significantly negative (p < 0.1), the signal is
         decaying.

    A decaying signal is **not robust** -- even if it was once strong, the
    effect is weakening and may not persist into the future.

    Parameters (via ``**kwargs``)
    -----------------------------
    window_size : int | None
        Number of observations per window (default n // 4).
    step : int | None
        Step size between windows (default window_size // 2).
    decay_significance : float
        P-value threshold for the slope's t-test to declare decay
        (default 0.1).
    """

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Short identifier for this validator."""
        return "signal_decay"

    @property
    def description(self) -> str:
        """One-line description of this validator."""
        return (
            "Rolling-window trend analysis: detects whether the signal "
            "strength is declining over time."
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
        """Run signal decay detection.

        Parameters
        ----------
        pair:
            Aligned weather-price data.
        test:
            A statistical test exposing a ``run(pair, **kwargs)`` method.
        result:
            The in-sample TestResult to validate.
        **kwargs:
            ``window_size`` (int, default n // 4),
            ``step`` (int, default window_size // 2),
            ``decay_significance`` (float, default 0.1).

        Returns
        -------
        ValidationResult
            ``is_robust`` is True when the signal is NOT decaying.
        """
        n = pair.n_observations
        window_size: int = int(
            kwargs.get("window_size", None) or (n // 4)  # type: ignore[arg-type]
        )
        step: int = int(
            kwargs.get("step", None) or (window_size // 2)  # type: ignore[arg-type]
        )
        decay_significance: float = float(
            kwargs.get("decay_significance", 0.1)  # type: ignore[arg-type]
        )

        if window_size < 10:
            raise ValidationError(
                f"Signal decay window_size must be >= 10, got {window_size}."
            )

        weather_series = pair.weather.series
        price_series = pair.price.series

        window_stats: list[dict] = []
        midpoints: list[float] = []
        abs_statistics: list[float] = []

        start = 0
        while start + window_size <= n:
            end = start + window_size
            w_slice = weather_series.iloc[start:end]
            p_slice = price_series.iloc[start:end]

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
                stat_value = abs(window_result.statistic)
            except Exception as exc:
                logger.warning(
                    "Decay window [%d:%d] test failed: %s: %s",
                    start,
                    end,
                    type(exc).__name__,
                    exc,
                )
                stat_value = 0.0
                window_result = TestResult(
                    test_name=result.test_name,
                    statistic=0.0,
                    p_value=1.0,
                    confidence=p_value_to_confidence(1.0),
                    details={"error": f"{type(exc).__name__}: {exc}"},
                )

            midpoint = (start + end) / 2.0
            midpoints.append(midpoint)
            abs_statistics.append(stat_value)

            window_stats.append(
                {
                    "start_idx": start,
                    "end_idx": end,
                    "midpoint": midpoint,
                    "start_date": str(sub_pair.overlap_start),
                    "end_date": str(sub_pair.overlap_end),
                    "statistic": window_result.statistic,
                    "abs_statistic": stat_value,
                    "p_value": window_result.p_value,
                }
            )

            start += step

        # Need at least 3 windows to fit a meaningful trend.
        if len(midpoints) < 3:
            logger.warning(
                "Signal decay: only %d windows, cannot fit trend.",
                len(midpoints),
            )
            return ValidationResult(
                method=self.name,
                is_robust=True,
                original_result=result,
                details={
                    "n_windows": len(midpoints),
                    "note": "Too few windows to assess decay.",
                    "windows": window_stats,
                },
            )

        # Fit linear trend: abs(statistic) ~ midpoint.
        x = np.array(midpoints)
        y = np.array(abs_statistics)
        slope, intercept, r_value, slope_p_value, std_err = linregress(x, y)

        is_decaying = slope < 0 and slope_p_value < decay_significance

        # Estimate half-life if decaying.
        estimated_half_life: float | None = None
        if is_decaying and abs(slope) > 1e-12:
            estimated_half_life = math.log(2) / abs(slope)

        is_robust = not is_decaying

        logger.info(
            "Signal decay: slope=%.6f, slope_p=%.4f, decaying=%s, robust=%s",
            slope,
            slope_p_value,
            is_decaying,
            is_robust,
        )

        return ValidationResult(
            method=self.name,
            is_robust=is_robust,
            original_result=result,
            details={
                "n_windows": len(midpoints),
                "window_size": window_size,
                "step": step,
                "slope": float(slope),
                "intercept": float(intercept),
                "r_squared": float(r_value**2),
                "slope_p_value": float(slope_p_value),
                "slope_std_err": float(std_err),
                "is_decaying": is_decaying,
                "estimated_half_life": estimated_half_life,
                "decay_significance": decay_significance,
                "windows": window_stats,
            },
        )
