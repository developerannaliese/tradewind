"""Tests that concrete classes satisfy the protocol definitions."""
from __future__ import annotations

from tradewind.signals.ensemble import EnsembleScorer
from tradewind.signals.hmm import HMMRegimeDetector
from tradewind.signals.protocols import SignalGenerator
from tradewind.signals.zscore import ZScoreGenerator
from tradewind.validation.decay import SignalDecayDetector
from tradewind.validation.monte_carlo import MonteCarloValidator
from tradewind.validation.multiple_testing import MultipleTestingCorrector
from tradewind.validation.protocols import Validator
from tradewind.validation.walk_forward import WalkForwardValidator


class TestSignalProtocols:
    """Signal generators should satisfy the SignalGenerator protocol."""

    def test_zscore_satisfies_protocol(self):
        assert isinstance(ZScoreGenerator(), SignalGenerator)

    def test_hmm_satisfies_protocol(self):
        assert isinstance(HMMRegimeDetector(), SignalGenerator)

    def test_ensemble_satisfies_protocol(self):
        assert isinstance(EnsembleScorer(), SignalGenerator)


class TestValidatorProtocols:
    """Validators should satisfy the Validator protocol."""

    def test_walk_forward_satisfies_validator_protocol(self):
        assert isinstance(WalkForwardValidator(), Validator)

    def test_monte_carlo_satisfies_validator_protocol(self):
        assert isinstance(MonteCarloValidator(), Validator)

    def test_multiple_testing_satisfies_validator_protocol(self):
        assert isinstance(MultipleTestingCorrector(), Validator)

    def test_decay_satisfies_validator_protocol(self):
        assert isinstance(SignalDecayDetector(), Validator)
