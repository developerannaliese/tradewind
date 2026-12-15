"""Validation procedures: walk-forward, permutation testing, correction, decay.

Built-in validators are registered automatically when this package is imported.
Third-party validators register via entry points in ``tradewind.validators``.
"""

from tradewind.registry import Registry
from tradewind.validation.decay import SignalDecayDetector
from tradewind.validation.monte_carlo import MonteCarloValidator
from tradewind.validation.multiple_testing import MultipleTestingCorrector
from tradewind.validation.walk_forward import WalkForwardValidator

#: Global registry of validators.
validators: Registry = Registry("tradewind.validators")

# Register built-in validators.
validators.register("walk_forward", WalkForwardValidator())
validators.register("monte_carlo", MonteCarloValidator())
validators.register("multiple_testing", MultipleTestingCorrector())
validators.register("decay", SignalDecayDetector())

__all__ = [
    "WalkForwardValidator",
    "MonteCarloValidator",
    "MultipleTestingCorrector",
    "SignalDecayDetector",
    "validators",
]
