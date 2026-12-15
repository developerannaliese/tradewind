"""Tests for tradewind.report.json_export -- JSON serialization reporter."""

from __future__ import annotations

import json
from datetime import date

from tradewind.report.json_export import JsonReporter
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


class TestJsonReporter:
    def test_json_reporter_returns_string(self):
        """render() without output_path returns a JSON string."""
        reporter = JsonReporter()
        result = reporter.render(_make_report())
        assert isinstance(result, str)
        assert len(result) > 0

    def test_json_valid_json(self):
        """The returned string is valid JSON."""
        reporter = JsonReporter()
        result = reporter.render(_make_report())
        parsed = json.loads(result)
        assert isinstance(parsed, dict)
        assert parsed["commodity"] == "coffee"

    def test_json_reporter_satisfies_protocol(self):
        """JsonReporter is a Reporter."""
        reporter = JsonReporter()
        assert isinstance(reporter, Reporter)
