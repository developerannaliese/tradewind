"""Tests for tradewind.analysis.protocols module.

Verifies that all 10 built-in test classes satisfy the StatisticalTest
protocol using isinstance checks (the protocol is @runtime_checkable).
"""
from __future__ import annotations

import pytest

from tradewind.analysis.protocols import StatisticalTest
from tradewind.analysis.causality import GrangerCausality
from tradewind.analysis.correlation import (
    LaggedCrossCorrelation,
    PearsonCorrelation,
    SpearmanCorrelation,
)
from tradewind.analysis.information import MutualInformation, TransferEntropy
from tradewind.analysis.regression import LinearRegression, MultipleRegression
from tradewind.analysis.spectral import SpectralAnalysis
from tradewind.analysis.wavelet import WaveletDecomposition


ALL_TEST_CLASSES = [
    PearsonCorrelation,
    SpearmanCorrelation,
    LaggedCrossCorrelation,
    GrangerCausality,
    MutualInformation,
    TransferEntropy,
    LinearRegression,
    MultipleRegression,
    SpectralAnalysis,
    WaveletDecomposition,
]


class TestAllTestsSatisfyProtocol:
    @pytest.mark.parametrize(
        "cls", ALL_TEST_CLASSES, ids=lambda c: c.__name__
    )
    def test_all_tests_satisfy_protocol(self, cls):
        instance = cls()
        assert isinstance(instance, StatisticalTest), (
            f"{cls.__name__} does not satisfy the StatisticalTest protocol"
        )
        # Also verify the required attributes/methods exist
        assert hasattr(instance, "name")
        assert hasattr(instance, "description")
        assert hasattr(instance, "run")
        assert hasattr(instance, "minimum_observations")
        # Check name and description return strings
        assert isinstance(instance.name, str)
        assert isinstance(instance.description, str)
        assert isinstance(instance.minimum_observations(), int)
