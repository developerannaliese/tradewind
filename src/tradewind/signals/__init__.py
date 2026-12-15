"""Signal generators: z-score thresholds, HMM regimes, ensembles.

Built-in generators are registered automatically when this package is imported.
Third-party generators register via entry points in ``tradewind.signal_generators``.
"""

from tradewind.registry import Registry
from tradewind.signals.ensemble import EnsembleScorer
from tradewind.signals.hmm import HMMRegimeDetector
from tradewind.signals.zscore import ZScoreGenerator

#: Global registry of signal generators.
generators: Registry = Registry("tradewind.signal_generators")

# Register built-in generators.
generators.register("zscore", ZScoreGenerator())
generators.register("hmm", HMMRegimeDetector())
generators.register("ensemble", EnsembleScorer())

__all__ = [
    "ZScoreGenerator",
    "HMMRegimeDetector",
    "EnsembleScorer",
    "generators",
]
