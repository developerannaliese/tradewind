"""Tests for tradewind.report.charts -- matplotlib chart reporter."""

from __future__ import annotations

import os
from datetime import date

import pytest

from tradewind.report.charts import ChartReporter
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


class TestChartReporter:
    def test_chart_reporter_satisfies_protocol(self):
        """ChartReporter is a Reporter."""
        reporter = ChartReporter()
        assert isinstance(reporter, Reporter)

    def test_chart_reporter_creates_file(self, tmp_path):
        """render() with output_path creates a file on disk."""
        reporter = ChartReporter()
        output_file = tmp_path / "test_chart.png"
        result = reporter.render(_make_report(), output_path=str(output_file))
        assert os.path.isfile(result)
        assert os.path.getsize(result) > 0
