"""Statistical tests for evaluating weather-price relationships.

Built-in tests are registered automatically when this package is imported.
Third-party tests register via entry points in ``tradewind.tests``.
"""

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
from tradewind.registry import Registry

#: Global registry of statistical tests.
tests: Registry = Registry("tradewind.tests")

# Register built-in tests.
tests.register("pearson", PearsonCorrelation())
tests.register("spearman", SpearmanCorrelation())
tests.register("lagged_xcorr", LaggedCrossCorrelation())
tests.register("granger", GrangerCausality())
tests.register("mutual_info", MutualInformation())
tests.register("transfer_entropy", TransferEntropy())
tests.register("linear_regression", LinearRegression())
tests.register("multiple_regression", MultipleRegression())
tests.register("spectral", SpectralAnalysis())
tests.register("wavelet", WaveletDecomposition())

__all__ = [
    "PearsonCorrelation",
    "SpearmanCorrelation",
    "LaggedCrossCorrelation",
    "GrangerCausality",
    "MutualInformation",
    "TransferEntropy",
    "LinearRegression",
    "MultipleRegression",
    "SpectralAnalysis",
    "WaveletDecomposition",
    "tests",
]
