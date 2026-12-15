"""JSON reporter for tradewind.

Serializes an :class:`AnalysisReport` to JSON, handling the numpy, pandas,
date, and enum types that :mod:`json` cannot encode by default.
"""
from __future__ import annotations

import dataclasses
import datetime
import enum
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tradewind.types import AnalysisReport

logger = logging.getLogger(__name__)


class _TradewindEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles tradewind and scientific types.

    Conversion rules (checked in order):
        - ``dataclasses`` -> dict via :func:`dataclasses.asdict`
        - ``enum.Enum`` -> ``.value``
        - ``pd.Series`` -> dict (index -> value)
        - ``pd.DataFrame`` -> list of row-dicts
        - ``pd.Timestamp`` / ``datetime.datetime`` / ``datetime.date`` -> ISO string
        - ``np.integer`` -> Python int
        - ``np.floating`` -> Python float
        - ``np.ndarray`` -> list
        - ``np.bool_`` -> Python bool
        - Everything else -> default behaviour (may raise ``TypeError``).
    """

    def default(self, o: Any) -> Any:  # noqa: D401 – overrides parent
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            return dataclasses.asdict(o)

        if isinstance(o, enum.Enum):
            return o.value

        if isinstance(o, pd.Series):
            return {
                str(k): self._convert_scalar(v) for k, v in o.items()
            }

        if isinstance(o, pd.DataFrame):
            return [
                {col: self._convert_scalar(val) for col, val in row.items()}
                for _, row in o.iterrows()
            ]

        if isinstance(o, (pd.Timestamp, datetime.datetime)):
            return o.isoformat()

        if isinstance(o, datetime.date):
            return o.isoformat()

        if isinstance(o, np.integer):
            return int(o)

        if isinstance(o, np.floating):
            return float(o)

        if isinstance(o, np.ndarray):
            return o.tolist()

        if isinstance(o, np.bool_):
            return bool(o)

        return super().default(o)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _convert_scalar(value: Any) -> Any:
        """Eagerly convert numpy/pandas scalars to Python natives."""
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, (pd.Timestamp, datetime.datetime)):
            return value.isoformat()
        if isinstance(value, datetime.date):
            return value.isoformat()
        return value


class JsonReporter:
    """Serialize an :class:`AnalysisReport` to JSON.

    When *output_path* is supplied the JSON is written to that file and the
    resolved path is returned.  Otherwise the JSON string itself is returned.
    """

    @property
    def name(self) -> str:  # noqa: D401
        """Reporter identifier."""
        return "json"

    def render(self, report: AnalysisReport, **kwargs: Any) -> str:
        """Serialize *report* to JSON.

        Parameters
        ----------
        report:
            A populated :class:`AnalysisReport`.
        output_path:
            Optional file path.  When provided the JSON is written to this
            file and the resolved absolute path is returned.  When omitted
            the JSON string is returned directly.
        indent:
            JSON indentation level.  Defaults to ``2``.

        Returns
        -------
        str
            Either the JSON string or the path to the written file.
        """
        output_path: str | None = kwargs.get("output_path")  # type: ignore[assignment]
        indent: int = int(kwargs.get("indent", 2))

        logger.info("Rendering JSON report")

        payload = dataclasses.asdict(report)
        json_str = json.dumps(payload, cls=_TradewindEncoder, indent=indent)

        if output_path is not None:
            resolved = Path(output_path).resolve()
            resolved.write_text(json_str, encoding="utf-8")
            logger.info("JSON report written to %s", resolved)
            return str(resolved)

        return json_str
