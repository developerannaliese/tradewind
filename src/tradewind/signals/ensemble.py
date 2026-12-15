"""Ensemble signal scorer.

Combines signals from multiple generators into a single consensus view,
weighting each generator by the strength of its statistical evidence.
"""
from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from datetime import datetime

from tradewind.types import AlignedPair, Signal, SignalDirection, TestResult

logger = logging.getLogger(__name__)


class EnsembleScorer:
    """No single signal generator is reliable.

    Ensemble scoring combines multiple generators (z-score + HMM + custom),
    weighting each by how strong its statistical evidence is.  A signal
    that all generators agree on is much more trustworthy than one from a
    single source.
    """

    # -- Protocol properties --------------------------------------------------

    @property
    def name(self) -> str:
        return "ensemble"

    @property
    def description(self) -> str:
        return (
            "Combines signals from multiple generators using evidence-"
            "weighted averaging and majority-vote direction."
        )

    # -- Core logic -----------------------------------------------------------

    def generate(
        self,
        pair: AlignedPair,
        test_results: list[TestResult],
        **kwargs: object,
    ) -> list[Signal]:
        """Merge signals from multiple generators into consensus signals.

        Args:
            pair:         Aligned weather + price data.
            test_results: Statistical test outputs used to derive per-test
                          evidence weights and, as a fallback, to generate
                          z-score signals.
            **kwargs:     Expected keys:
                          - ``signal_lists`` (list[list[Signal]]): Signal
                            lists from individual generators.

        Returns:
            A list of :class:`Signal` instances with averaged strengths
            and majority-vote directions.
        """
        signal_lists: list[list[Signal]] | None = kwargs.get("signal_lists")  # type: ignore[assignment]

        if not signal_lists:
            logger.info(
                "No signal_lists provided; falling back to ZScoreGenerator."
            )
            from tradewind.signals.zscore import ZScoreGenerator

            zscore_signals = ZScoreGenerator().generate(
                pair, test_results, **kwargs
            )
            return zscore_signals

        # Build evidence weights from test results.
        weights = self._evidence_weights(test_results)

        # Group all signals by timestamp across generators.
        by_timestamp: defaultdict[datetime, list[tuple[Signal, float]]] = (
            defaultdict(list)
        )

        for idx, signal_list in enumerate(signal_lists):
            weight = weights[idx] if idx < len(weights) else 1.0
            for signal in signal_list:
                by_timestamp[signal.timestamp].append((signal, weight))

        # Produce one consensus signal per timestamp.
        ensemble_signals: list[Signal] = []

        for timestamp in sorted(by_timestamp):
            entries = by_timestamp[timestamp]
            direction = self._majority_direction(entries)
            strength = self._weighted_strength(entries)

            if direction is SignalDirection.FLAT and strength == 0.0:
                continue

            ensemble_signals.append(
                Signal(
                    timestamp=timestamp,
                    direction=direction,
                    strength=strength,
                    source=self.name,
                    metadata={
                        "n_sources": len(entries),
                        "sources": list({s.source for s, _ in entries}),
                    },
                )
            )

        logger.info(
            "EnsembleScorer produced %d consensus signals from %d "
            "generator(s) across %d unique timestamps.",
            len(ensemble_signals),
            len(signal_lists),
            len(by_timestamp),
        )
        return ensemble_signals

    # -- Helpers --------------------------------------------------------------

    @staticmethod
    def _evidence_weights(test_results: list[TestResult]) -> list[float]:
        """Derive per-generator weights from test p-values.

        Lower p-values yield higher weights via ``-log10(max(p, 1e-10))``.
        """
        return [
            -math.log10(max(r.p_value, 1e-10)) for r in test_results
        ]

    @staticmethod
    def _majority_direction(
        entries: list[tuple[Signal, float]],
    ) -> SignalDirection:
        """Return the most common direction; FLAT on a tie."""
        counter: Counter[SignalDirection] = Counter()
        for signal, _ in entries:
            counter[signal.direction] += 1

        if not counter:
            return SignalDirection.FLAT

        most_common = counter.most_common(2)
        if len(most_common) > 1 and most_common[0][1] == most_common[1][1]:
            return SignalDirection.FLAT

        return most_common[0][0]

    @staticmethod
    def _weighted_strength(
        entries: list[tuple[Signal, float]],
    ) -> float:
        """Compute the evidence-weighted average signal strength."""
        total_weight = sum(w for _, w in entries)
        if total_weight == 0.0:
            return 0.0
        return sum(s.strength * w for s, w in entries) / total_weight
