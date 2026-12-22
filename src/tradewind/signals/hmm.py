"""HMM regime detection signal generator (optional dependency: hmmlearn).

Uses a 2-state Gaussian Hidden Markov Model to identify "extreme weather"
vs "normal weather" regimes, generating signals only during extreme periods.
"""
from __future__ import annotations

import logging
from datetime import datetime

import numpy as np

from tradewind.errors import TestError
from tradewind.types import AlignedPair, Signal, SignalDirection, TestResult

logger = logging.getLogger(__name__)

_EXTREME_STRENGTH = 0.7


class HMMRegimeDetector:
    """Instead of a fixed threshold, the HMM learns when the weather is in
    an 'extreme' vs 'normal' regime from the data itself.

    Signals are only generated during extreme regimes -- the model decides
    when that is, not an arbitrary cutoff.
    """

    def __init__(self) -> None:
        self._n_components = 2
        self._covariance_type = "full"
        self._n_iter = 100
        self._random_state = 42

    # -- Protocol properties --------------------------------------------------

    @property
    def name(self) -> str:
        return "hmm_regime"

    @property
    def description(self) -> str:
        return (
            "Fits a 2-state Hidden Markov Model to the weather series to "
            "detect extreme-weather regimes and generate signals accordingly."
        )

    # -- Core logic -----------------------------------------------------------

    def generate(
        self,
        pair: AlignedPair,
        test_results: list[TestResult],
        **kwargs: object,
    ) -> list[Signal]:
        """Fit an HMM and generate signals during extreme-weather regimes.

        Args:
            pair:         Aligned weather + price data.
            test_results: Statistical test outputs used to infer signal
                          direction during extreme regimes.
            **kwargs:     Reserved for future use.

        Returns:
            A list of :class:`Signal` instances, one per day that falls
            within the extreme-weather regime.

        Raises:
            TestError: If ``hmmlearn`` is not installed.
        """
        try:
            from hmmlearn.hmm import GaussianHMM  # type: ignore[import-untyped]

            # ConvergenceWarning location varies across hmmlearn versions.
            try:
                from sklearn.exceptions import ConvergenceWarning  # type: ignore[import-untyped]
            except ImportError:
                ConvergenceWarning = UserWarning  # type: ignore[misc,assignment]
        except ImportError as exc:
            raise TestError(
                "hmmlearn is not installed. Install it with: "
                "pip install tradewind[hmm]"
            ) from exc

        import warnings

        weather = pair.weather.series
        X = weather.values.reshape(-1, 1)

        model = GaussianHMM(
            n_components=self._n_components,
            covariance_type=self._covariance_type,
            n_iter=self._n_iter,
            random_state=self._random_state,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            model.fit(X)

        if not model.monitor_.converged:
            logger.warning(
                "HMM did not converge after %d iterations; "
                "results may be unreliable.",
                self._n_iter,
            )

        hidden_states = model.predict(X)

        # The state with higher variance is the "extreme" regime.
        variances = np.array([
            model.covars_[i].flatten()[0] for i in range(self._n_components)
        ])
        extreme_state = int(np.argmax(variances))

        logger.info(
            "HMM fitted: state variances=%s, extreme_state=%d.",
            variances.tolist(),
            extreme_state,
        )

        # Determine signal direction from test results.
        direction = self._infer_direction(test_results)

        signals: list[Signal] = []

        for i, state in enumerate(hidden_states):
            if state != extreme_state:
                continue

            timestamp = weather.index[i].to_pydatetime()
            if not isinstance(timestamp, datetime):
                timestamp = datetime(
                    timestamp.year, timestamp.month, timestamp.day
                )

            signals.append(
                Signal(
                    timestamp=timestamp,
                    direction=direction,
                    strength=_EXTREME_STRENGTH,
                    source=self.name,
                    metadata={"hidden_state": int(state)},
                )
            )

        logger.info(
            "HMMRegimeDetector produced %d signals from %d observations.",
            len(signals),
            pair.n_observations,
        )
        return signals

    # -- Helpers --------------------------------------------------------------

    @staticmethod
    def _infer_direction(test_results: list[TestResult]) -> SignalDirection:
        """Choose direction via weighted majority vote across signed test statistics.

        Uses ``1 - p_value`` weighting so that more significant results
        have more influence.  Only tests whose statistics can be negative
        (correlation-type tests) participate in the vote.  Returns SHORT
        if the negative evidence outweighs the positive, LONG otherwise.
        """
        negative_weight = 0.0
        positive_weight = 0.0
        for result in test_results:
            if result.statistic < 0:
                negative_weight += 1.0 - result.p_value
            elif result.statistic > 0:
                is_signed = (
                    result.effect_size is not None
                    and abs(result.effect_size - abs(result.statistic)) < 1e-9
                )
                if is_signed:
                    positive_weight += 1.0 - result.p_value
        if negative_weight > positive_weight:
            return SignalDirection.SHORT
        return SignalDirection.LONG
