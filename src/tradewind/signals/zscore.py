"""Z-score threshold signal generator.

Generates trading signals when weather observations deviate significantly
from their recent rolling average, using the statistical relationship
between weather and price to determine signal direction.
"""
from __future__ import annotations

import logging
from datetime import datetime

import numpy as np

from tradewind.errors import InsufficientDataError
from tradewind.types import AlignedPair, Signal, SignalDirection, TestResult

logger = logging.getLogger(__name__)


class ZScoreGenerator:
    """The simplest signal: 'weather is abnormally extreme right now'.

    A z-score of 2 means the weather is 2 standard deviations from its
    recent average -- something unusual is happening.  The direction is
    set by the statistical relationship: if hot weather correlates with
    HIGHER prices, extreme heat generates a LONG signal.
    """

    def __init__(self, threshold: float = 2.0) -> None:
        self._threshold = threshold

    # -- Protocol properties --------------------------------------------------

    @property
    def name(self) -> str:
        return "zscore"

    @property
    def description(self) -> str:
        return (
            "Generates signals when the weather z-score exceeds a "
            f"rolling threshold of {self._threshold}."
        )

    # -- Core logic -----------------------------------------------------------

    def generate(
        self,
        pair: AlignedPair,
        test_results: list[TestResult],
        **kwargs: object,
    ) -> list[Signal]:
        """Produce signals for every day that breaches the z-score threshold.

        Args:
            pair:         Aligned weather + price data.
            test_results: Statistical test outputs used to infer direction.
            **kwargs:     Optional overrides:
                          - ``window`` (int): rolling window in days (default 90).

        Returns:
            A list of :class:`Signal` instances, one per day that exceeds
            the threshold.

        Raises:
            InsufficientDataError: If the pair has fewer than
                ``window + 30`` observations.
        """
        window: int = int(kwargs.get("window", 90))  # type: ignore[arg-type]
        min_obs = window + 30

        if pair.n_observations < min_obs:
            raise InsufficientDataError(
                f"ZScoreGenerator requires at least {min_obs} observations "
                f"(window={window} + 30 buffer), but pair has "
                f"{pair.n_observations}."
            )

        # Determine whether the weather-price relationship is negative.
        flip = self._should_flip(test_results)

        weather = pair.weather.series
        rolling_mean = weather.rolling(window=window).mean()
        rolling_std = weather.rolling(window=window).std(ddof=1)

        signals: list[Signal] = []

        for i in range(window, len(weather)):
            std = rolling_std.iloc[i]
            if std == 0 or np.isnan(std):
                continue

            z = (weather.iloc[i] - rolling_mean.iloc[i]) / std
            direction = self._direction_from_z(z, flip)

            if direction is SignalDirection.FLAT:
                continue

            strength = min(abs(z) / 4.0, 1.0)
            timestamp = weather.index[i].to_pydatetime()
            if not isinstance(timestamp, datetime):
                timestamp = datetime(
                    timestamp.year, timestamp.month, timestamp.day
                )

            signals.append(
                Signal(
                    timestamp=timestamp,
                    direction=direction,
                    strength=strength,
                    source=self.name,
                    metadata={"z_score": float(z), "window": window},
                )
            )

        logger.info(
            "ZScoreGenerator produced %d signals from %d observations "
            "(threshold=%.1f, window=%d).",
            len(signals),
            pair.n_observations,
            self._threshold,
            window,
        )
        return signals

    # -- Helpers --------------------------------------------------------------

    @staticmethod
    def _should_flip(test_results: list[TestResult]) -> bool:
        """Return True if the weight of evidence suggests a negative relationship.

        Uses a weighted majority vote across all tests with signed statistics
        (correlation-type tests where sign indicates direction). Tests whose
        statistics are always non-negative (F-stats, MI, etc.) are excluded.
        Each vote is weighted by ``1 - p_value`` so that more significant
        results have more influence.
        """
        negative_weight = 0.0
        positive_weight = 0.0
        for result in test_results:
            # F-statistics, MI, and TE are always non-negative and carry no
            # directional information -- skip them.
            if result.statistic < 0:
                negative_weight += 1.0 - result.p_value
            elif result.statistic > 0:
                # Only count positive if the test *can* produce negatives.
                # Heuristic: tests with effect_size identical to statistic
                # (MI, TE) are unsigned; correlation tests have effect_size
                # = abs(statistic).
                is_signed = (
                    result.effect_size is not None
                    and abs(result.effect_size - abs(result.statistic)) < 1e-9
                )
                if is_signed:
                    positive_weight += 1.0 - result.p_value
        return negative_weight > positive_weight

    def _direction_from_z(
        self, z: float, flip: bool
    ) -> SignalDirection:
        """Map a z-score to a signal direction, optionally flipped."""
        if z > self._threshold:
            direction = SignalDirection.LONG
        elif z < -self._threshold:
            direction = SignalDirection.SHORT
        else:
            return SignalDirection.FLAT

        if flip:
            direction = (
                SignalDirection.SHORT
                if direction is SignalDirection.LONG
                else SignalDirection.LONG
            )
        return direction
