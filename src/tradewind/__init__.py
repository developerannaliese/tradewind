"""tradewind — Validate whether weather signals predict commodity prices.

Quick start::

    from tradewind import validate
    report = validate("coffee", "São Paulo")

Or from the CLI::

    tradewind analyze coffee "São Paulo"
"""

from tradewind._version import __version__
from tradewind.config import PipelineConfig
from tradewind.pipeline.builder import PipelineBuilder
from tradewind.pipeline.runner import Pipeline
from tradewind.types import (
    AlignedPair,
    AnalysisReport,
    BacktestResult,
    Confidence,
    Signal,
    SignalDirection,
    TestResult,
    TimeSeries,
    ValidationResult,
    p_value_to_confidence,
)


def validate(
    commodity: str,
    location: str,
    weather_variable: str = "temperature_2m_mean",
    config: PipelineConfig | None = None,
) -> AnalysisReport:
    """One-call validation: does weather at *location* predict *commodity* prices?

    This is the simplest entry point. For more control, use
    :class:`Pipeline` or :class:`PipelineBuilder` directly.

    Args:
        commodity:        Commodity name (e.g. "coffee", "wheat") or ticker.
        location:         Location name (e.g. "São Paulo") or "lat,lon".
        weather_variable: Open-Meteo variable to test.
        config:           Optional pipeline configuration overrides.

    Returns:
        A complete :class:`AnalysisReport`.
    """
    return Pipeline().run(commodity, location, weather_variable, config)


def analyze(
    commodity: str,
    location: str,
    weather_variable: str = "temperature_2m_mean",
    config: PipelineConfig | None = None,
) -> AnalysisReport:
    """Alias for :func:`validate`."""
    return validate(commodity, location, weather_variable, config)


__all__ = [
    "__version__",
    "validate",
    "analyze",
    "Pipeline",
    "PipelineBuilder",
    "PipelineConfig",
    "AlignedPair",
    "AnalysisReport",
    "BacktestResult",
    "Confidence",
    "Signal",
    "SignalDirection",
    "TestResult",
    "TimeSeries",
    "ValidationResult",
    "p_value_to_confidence",
]
