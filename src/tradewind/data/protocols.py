"""Protocol definition for tradewind data sources.

Any class that satisfies this protocol can be registered as a data source
and used in the pipeline. Built-in sources (Open-Meteo, Yahoo Finance) and
user-defined sources all implement this interface.
"""
from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from tradewind.types import TimeSeries


@runtime_checkable
class DataSource(Protocol):
    """A source of time series data (weather, prices, or anything else).

    Implement this to add a new data source. Register it via entry points
    in your pyproject.toml or manually with the data source registry.
    """

    @property
    def name(self) -> str:
        """Human-readable name for this data source."""
        ...

    def fetch(
        self,
        identifier: str,
        start_date: date | None = None,
        end_date: date | None = None,
        **kwargs: object,
    ) -> TimeSeries:
        """Fetch a time series for the given identifier.

        Parameters
        ----------
        identifier:
            What to fetch. Interpretation depends on the source:
            - Weather: a location name or "lat,lon" string
            - Prices: a ticker symbol or commodity name
        start_date:
            Start of the requested range. None means source default.
        end_date:
            End of the requested range. None means today.
        **kwargs:
            Source-specific options (e.g. weather_variable for weather sources).

        Returns
        -------
        TimeSeries
            The fetched data with a DatetimeIndex.

        Raises
        ------
        DataError
            If the fetch fails (network error, unknown identifier, etc.).
        InsufficientDataError
            If the source returns too few data points.
        """
        ...

    def supports(self, identifier: str) -> bool:
        """Return True if this source can handle the given identifier."""
        ...
