"""Open-Meteo historical weather data source.

Fetches daily weather data from the Open-Meteo Archive API, which provides
free access to historical weather data from 1940 to present with no API key.

API docs: https://open-meteo.com/en/docs/historical-weather-api
Archive endpoint: https://archive-api.open-meteo.com/v1/archive
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import httpx
import pandas as pd

from tradewind.config import ConfigError, resolve_location
from tradewind.errors import DataError, InsufficientDataError
from tradewind.types import TimeSeries

logger = logging.getLogger(__name__)

_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

#: Minimum number of data points required for meaningful analysis.
_MIN_DATA_POINTS = 30


class OpenMeteoSource:
    """Fetch historical daily weather data from the Open-Meteo Archive API.

    This class satisfies the :class:`~tradewind.data.protocols.DataSource`
    protocol via structural subtyping (duck typing) -- no explicit
    inheritance is needed.

    Examples
    --------
    >>> source = OpenMeteoSource()
    >>> ts = source.fetch("Chicago, USA", weather_variable="precipitation_sum")
    >>> ts.name
    'precipitation_sum @ Chicago, USA'
    """

    @property
    def name(self) -> str:
        """Human-readable name for this data source."""
        return "openmeteo"

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fetch(
        self,
        identifier: str,
        start_date: date | None = None,
        end_date: date | None = None,
        **kwargs: object,
    ) -> TimeSeries:
        """Fetch daily weather data for a location.

        Parameters
        ----------
        identifier:
            Either a location name recognised by
            :func:`~tradewind.config.resolve_location` (e.g.
            ``"Chicago, USA"``) **or** a literal ``"lat,lon"`` string
            (e.g. ``"41.88,-87.63"``).
        start_date:
            First day of the requested range.  Defaults to 5 years ago.
        end_date:
            Last day of the requested range.  Defaults to yesterday
            (the Open-Meteo archive typically has a ~2-day delay).
        **kwargs:
            ``weather_variable`` -- the daily variable to request.
            Defaults to ``"temperature_2m_mean"``.

        Returns
        -------
        TimeSeries
            Daily weather values with a ``DatetimeIndex``.

        Raises
        ------
        DataError
            On HTTP errors or if the response is missing expected data.
        InsufficientDataError
            If fewer than 30 data points are returned.
        """
        weather_variable: str = str(
            kwargs.get("weather_variable", "temperature_2m_mean")
        )

        latitude, longitude = self._resolve_coords(identifier)

        if start_date is None:
            start_date = date.today() - timedelta(days=5 * 365)
        if end_date is None:
            # Archive API has ~2-day delay; default to yesterday.
            end_date = date.today() - timedelta(days=1)

        logger.info(
            "Fetching %s for (%.4f, %.4f) from %s to %s",
            weather_variable,
            latitude,
            longitude,
            start_date,
            end_date,
        )

        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": weather_variable,
            "timezone": "UTC",
        }

        try:
            response = httpx.get(_ARCHIVE_URL, params=params, timeout=30.0)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise DataError(
                f"Open-Meteo returned HTTP {exc.response.status_code}: "
                f"{exc.response.text[:300]}"
            ) from exc
        except httpx.RequestError as exc:
            raise DataError(
                f"Failed to connect to Open-Meteo: {exc}"
            ) from exc

        data = response.json()

        # ----------------------------------------------------------
        # Parse the response
        # ----------------------------------------------------------
        daily = data.get("daily")
        if daily is None:
            raise DataError(
                "Open-Meteo response missing 'daily' key. "
                f"Response keys: {list(data.keys())}"
            )

        dates = daily.get("time")
        values = daily.get(weather_variable)

        if dates is None or values is None:
            raise DataError(
                f"Open-Meteo response missing expected fields. "
                f"'daily' keys: {list(daily.keys())}"
            )

        # Build a pandas Series, dropping any None/null values that
        # Open-Meteo may insert for days with missing observations.
        index = pd.to_datetime(dates)
        series = pd.Series(values, index=index, dtype="float64", name=weather_variable)
        series = series.dropna()

        if len(series) < _MIN_DATA_POINTS:
            raise InsufficientDataError(
                f"Open-Meteo returned only {len(series)} non-null data points "
                f"for {weather_variable} (minimum {_MIN_DATA_POINTS} required)."
            )

        logger.info(
            "Received %d data points for %s @ %s",
            len(series),
            weather_variable,
            identifier,
        )

        # Determine a human-friendly unit from the API metadata if available.
        units = data.get("daily_units", {})
        unit = units.get(weather_variable, "")

        return TimeSeries(
            name=f"{weather_variable} @ {identifier}",
            series=series,
            unit=unit,
            source="openmeteo",
            metadata={
                "latitude": latitude,
                "longitude": longitude,
                "weather_variable": weather_variable,
            },
        )

    def supports(self, identifier: str) -> bool:
        """Return ``True`` if *identifier* can be resolved to coordinates.

        A comma-separated lat/lon pair (e.g. ``"41.88,-87.63"``) is
        always supported.  Named locations are supported when they match
        a known entry in ``config.LOCATIONS``.
        """
        try:
            self._resolve_coords(identifier)
            return True
        except (DataError, ConfigError):
            return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_coords(identifier: str) -> tuple[float, float]:
        """Resolve *identifier* to a ``(latitude, longitude)`` pair.

        Named locations (e.g. ``"Chicago, USA"``) are tried first via
        :func:`config.resolve_location`.  If the name lookup fails and
        the identifier looks like a ``"lat,lon"`` numeric pair, it is
        parsed as coordinates.

        Raises
        ------
        DataError
            If a ``"lat,lon"`` string cannot be parsed.
        ConfigError
            If a named location is not found and the identifier is not
            a valid numeric ``"lat,lon"`` pair.
        """
        # Always try the named-location lookup first so that
        # "Chicago, USA" is never mistaken for a lat/lon string.
        try:
            return resolve_location(identifier)
        except ConfigError:
            pass

        # Fall back to parsing as "lat,lon" if the name lookup failed.
        if "," in identifier:
            parts = identifier.split(",", maxsplit=1)
            try:
                lat = float(parts[0].strip())
                lon = float(parts[1].strip())
            except ValueError as exc:
                raise DataError(
                    f"Could not parse lat,lon from {identifier!r}: {exc}"
                ) from exc
            return lat, lon

        # Re-raise the original ConfigError with the helpful message.
        return resolve_location(identifier)
