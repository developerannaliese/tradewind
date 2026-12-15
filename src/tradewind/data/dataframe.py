"""Adapter that wraps user-supplied DataFrames as a DataSource.

This lets users plug their own data into tradewind without needing to
implement the full DataSource protocol. Just pass a DataFrame with a
DatetimeIndex and a column name.

Usage:
    import pandas as pd
    from tradewind.data.dataframe import DataFrameSource

    my_data = pd.read_csv("proprietary_weather.csv", parse_dates=["date"], index_col="date")
    source = DataFrameSource(my_data, name="proprietary")
    ts = source.fetch("temperature")  # fetches the "temperature" column
"""

from __future__ import annotations

import logging

import pandas as pd

from tradewind.errors import DataError
from tradewind.types import TimeSeries

logger = logging.getLogger(__name__)


class DataFrameSource:
    """A data source backed by a user-supplied :class:`~pandas.DataFrame`.

    This adapter makes it trivial to plug any tabular data into the tradewind
    pipeline — CSV files, database exports, proprietary feeds — as long as the
    data lives in a DataFrame with a :class:`~pandas.DatetimeIndex`.

    Args:
        df:   A DataFrame whose index is a DatetimeIndex.
        name: A short identifier for this source (shown in logs and reports).

    Raises:
        DataError: If *df* does not have a DatetimeIndex.
    """

    def __init__(self, df: pd.DataFrame, name: str = "dataframe") -> None:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise DataError(
                f"DataFrame must have a DatetimeIndex, "
                f"got {type(df.index).__name__}"
            )
        self._df = df
        self._name = name
        logger.info(
            "DataFrameSource %r created with %d rows and columns: %s",
            name,
            len(df),
            list(df.columns),
        )

    @property
    def name(self) -> str:
        """Return the human-readable name of this data source."""
        return self._name

    def fetch(
        self,
        identifier: str,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        **kwargs: object,
    ) -> TimeSeries:
        """Fetch a column from the DataFrame as a :class:`TimeSeries`.

        Args:
            identifier: Column name to extract.
            start_date: Optional inclusive start date for slicing.  Accepts
                        anything pandas can interpret as a date.
            end_date:   Optional inclusive end date for slicing.  Accepts
                        anything pandas can interpret as a date.
            **kwargs:   Accepted for protocol compatibility; ignored.

        Returns:
            A :class:`~tradewind.types.TimeSeries` containing the requested
            column's data, optionally filtered by date range.

        Raises:
            DataError: If *identifier* is not a column in the DataFrame.
        """
        if identifier not in self._df.columns:
            raise DataError(
                f"Column {identifier!r} not found in DataFrame. "
                f"Available columns: {list(self._df.columns)}"
            )

        series: pd.Series = self._df[identifier].copy()

        if start_date is not None:
            series = series.loc[start_date:]  # type: ignore[misc]
        if end_date is not None:
            series = series.loc[:end_date]  # type: ignore[misc]

        logger.debug(
            "Fetched %r from %r: %d observations",
            identifier,
            self._name,
            len(series),
        )

        return TimeSeries(
            name=identifier,
            series=series,
            source=self._name,
        )

    def supports(self, identifier: str) -> bool:
        """Check whether *identifier* is available in this source.

        Args:
            identifier: Column name to look up.

        Returns:
            ``True`` if the column exists in the DataFrame, ``False`` otherwise.
        """
        return identifier in self._df.columns
