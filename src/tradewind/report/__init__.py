"""Reporters: terminal, charts, JSON, CSV.

Built-in reporters are registered automatically when this package is imported.
Third-party reporters register via entry points in ``tradewind.reporters``.
"""

from tradewind.registry import Registry
from tradewind.report.charts import ChartReporter
from tradewind.report.csv_export import CsvReporter
from tradewind.report.json_export import JsonReporter
from tradewind.report.terminal import TerminalReporter

#: Global registry of reporters.
reporters: Registry = Registry("tradewind.reporters")

# Register built-in reporters.
reporters.register("terminal", TerminalReporter())
reporters.register("json", JsonReporter())
reporters.register("csv", CsvReporter())
reporters.register("chart", ChartReporter())

__all__ = [
    "TerminalReporter",
    "JsonReporter",
    "CsvReporter",
    "ChartReporter",
    "reporters",
]
