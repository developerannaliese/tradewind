"""Protocol definition for tradewind reporters."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from tradewind.types import AnalysisReport


@runtime_checkable
class Reporter(Protocol):
    """Renders an AnalysisReport to some output format."""

    @property
    def name(self) -> str: ...

    def render(self, report: AnalysisReport, **kwargs: object) -> str | None:
        """Render the report. Returns the output string/path, or None for stdout."""
        ...
