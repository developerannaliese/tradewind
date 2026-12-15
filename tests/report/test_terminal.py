"""Tests for tradewind.report.terminal -- Rich terminal reporter."""

from __future__ import annotations

from datetime import date

from tradewind.report.protocols import Reporter
from tradewind.report.terminal import TerminalReporter
from tradewind.types import AnalysisReport, Confidence, TestResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_report() -> AnalysisReport:
    return AnalysisReport(
        commodity="coffee",
        weather_location="Sao Paulo",
        weather_variable="temperature_2m_mean",
        date_range=(date(2020, 1, 1), date(2024, 12, 31)),
        n_observations=1000,
        test_results=[
            TestResult(
                test_name="pearson",
                statistic=0.45,
                p_value=0.001,
                confidence=Confidence.HIGH,
                effect_size=0.45,
            ),
        ],
        overall_confidence=Confidence.HIGH,
        summary="Strong correlation detected.",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTerminalReporter:
    def test_terminal_reporter_renders(self):
        """render() should not crash and should return None."""
        reporter = TerminalReporter()
        report = _make_report()
        result = reporter.render(report)
        assert result is None

    def test_terminal_reporter_satisfies_protocol(self):
        """TerminalReporter is a Reporter."""
        reporter = TerminalReporter()
        assert isinstance(reporter, Reporter)
