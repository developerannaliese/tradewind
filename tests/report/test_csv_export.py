"""Tests for tradewind.report.csv_export -- CSV flattening reporter."""

from __future__ import annotations

from datetime import date

from tradewind.report.csv_export import CsvReporter
from tradewind.report.protocols import Reporter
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


class TestCsvReporter:
    def test_csv_reporter_returns_string(self):
        """render() returns a CSV string."""
        reporter = CsvReporter()
        result = reporter.render(_make_report())
        assert isinstance(result, str)
        assert len(result) > 0

    def test_csv_has_header(self):
        """The first line contains expected column names."""
        reporter = CsvReporter()
        result = reporter.render(_make_report())
        header = result.splitlines()[0]
        assert "test_name" in header
        assert "statistic" in header
        assert "p_value" in header
        assert "confidence" in header

    def test_csv_reporter_satisfies_protocol(self):
        """CsvReporter is a Reporter."""
        reporter = CsvReporter()
        assert isinstance(reporter, Reporter)
