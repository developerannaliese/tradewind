"""CSV reporter for tradewind.

Flattens the statistical test results of an :class:`AnalysisReport` into a
simple CSV with one row per :class:`TestResult`.
"""
from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Any

from tradewind.types import AnalysisReport

logger = logging.getLogger(__name__)

_COLUMNS = [
    "test_name",
    "statistic",
    "p_value",
    "confidence",
    "effect_size",
    "optimal_lag",
]


class CsvReporter:
    """Flatten test results from an :class:`AnalysisReport` into CSV.

    Each row corresponds to a single :class:`TestResult`.  When *output_path*
    is supplied the CSV is written to that file and the resolved path is
    returned; otherwise the CSV string is returned directly.
    """

    @property
    def name(self) -> str:  # noqa: D401
        """Reporter identifier."""
        return "csv"

    def render(self, report: AnalysisReport, **kwargs: Any) -> str:
        """Render *report* test results as CSV.

        Parameters
        ----------
        report:
            A populated :class:`AnalysisReport`.
        output_path:
            Optional file path.  When provided the CSV is written to this
            file and the resolved absolute path is returned.  When omitted
            the CSV string is returned directly.

        Returns
        -------
        str
            Either the CSV string or the path to the written file.
        """
        output_path: str | None = kwargs.get("output_path")  # type: ignore[assignment]

        logger.info("Rendering CSV report")

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=_COLUMNS)
        writer.writeheader()

        for tr in report.test_results:
            writer.writerow(
                {
                    "test_name": tr.test_name,
                    "statistic": tr.statistic,
                    "p_value": tr.p_value,
                    "confidence": tr.confidence.value,
                    "effect_size": tr.effect_size if tr.effect_size is not None else "",
                    "optimal_lag": tr.optimal_lag if tr.optimal_lag is not None else "",
                }
            )

        csv_str = buf.getvalue()

        if output_path is not None:
            resolved = Path(output_path).resolve()
            resolved.write_text(csv_str, encoding="utf-8")
            logger.info("CSV report written to %s", resolved)
            return str(resolved)

        return csv_str
