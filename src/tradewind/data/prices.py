"""Yahoo Finance commodity price data source.

Fetches historical daily closing prices for commodity futures using the
yfinance library. Maps human-readable commodity names to ticker symbols
via the config module.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd
import yfinance

from tradewind.config import ConfigError, resolve_ticker
from tradewind.errors import DataError, InsufficientDataError
from tradewind.types import TimeSeries

logger = logging.getLogger(__name__)

#: Minimum number of data points required for meaningful analysis.
_MIN_DATA_POINTS = 30


class YahooFinanceSource:
    """Fetch historical daily commodity prices from Yahoo Finance.

    This class satisfies the :class:`~tradewind.data.protocols.DataSource`
    protocol via structural subtyping (duck typing) -- no explicit
    inheritance is needed.

    Examples
    --------
    >>> source = YahooFinanceSource()
    >>> ts = source.fetch("coffee")
    >>> ts.source
    'yahoo'
    """

    @property
    def name(self) -> str:
        """Human-readable name for this data source."""
        return "yahoo"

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
        """Fetch daily closing prices for a commodity.

        Parameters
        ----------
        identifier:
            Either a human-readable commodity name (e.g. ``"coffee"``,
            ``"wheat"``) that is resolved via
            :func:`~tradewind.config.resolve_ticker`, or a raw Yahoo
            Finance ticker symbol (e.g. ``"KC=F"``).
        start_date:
            First day of the requested range.  Defaults to 5 years ago.
        end_date:
            Last day of the requested range.  Defaults to today.
        **kwargs:
            Currently unused; accepted for protocol compatibility.

        Returns
        -------
        TimeSeries
            Daily closing prices with a ``DatetimeIndex``.

        Raises
        ------
        DataError
            If yfinance returns no data for the ticker.
        InsufficientDataError
            If fewer than 30 data points are returned.
        """
        ticker = self._resolve_ticker(identifier)

        if start_date is None:
            start_date = date.today() - timedelta(days=5 * 365)
        if end_date is None:
            end_date = date.today()

        logger.info(
            "Downloading %s (%s) from %s to %s",
            identifier,
            ticker,
            start_date,
            end_date,
        )

        # yfinance.download() expects string dates in YYYY-MM-DD format.
        df: pd.DataFrame = yfinance.download(
            ticker,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
            auto_adjust=True,
            progress=False,
        )

        if df is None or df.empty:
            raise DataError(
                f"Yahoo Finance returned no data for ticker {ticker!r} "
                f"({identifier!r}) between {start_date} and {end_date}."
            )

        # ----------------------------------------------------------
        # Extract the Close column.
        #
        # yfinance.download() may return a DataFrame with a MultiIndex
        # on the columns (level 0 = Price, level 1 = Ticker) even for
        # a single ticker when using recent versions.  We handle both
        # the simple and MultiIndex cases.
        # ----------------------------------------------------------
        close: pd.Series
        if isinstance(df.columns, pd.MultiIndex):
            # MultiIndex columns: ("Close", "KC=F"), ("Open", "KC=F"), ...
            if "Close" in df.columns.get_level_values(0):
                close_data = df["Close"]
                if isinstance(close_data, pd.DataFrame):
                    close = close_data.iloc[:, 0]
                else:
                    close = close_data
            else:
                raise DataError(
                    f"Yahoo Finance data for {ticker!r} has no 'Close' column. "
                    f"Available columns: {list(df.columns.get_level_values(0).unique())}"
                )
        else:
            if "Close" not in df.columns:
                raise DataError(
                    f"Yahoo Finance data for {ticker!r} has no 'Close' column. "
                    f"Available columns: {list(df.columns)}"
                )
            close = df["Close"]

        # Ensure we have a clean pd.Series with a DatetimeIndex.
        series = close.dropna().squeeze()
        if isinstance(series, pd.DataFrame):
            # Edge case: squeeze didn't reduce to Series.
            series = series.iloc[:, 0]
        series.name = identifier
        series.index = pd.DatetimeIndex(series.index)

        if len(series) < _MIN_DATA_POINTS:
            raise InsufficientDataError(
                f"Yahoo Finance returned only {len(series)} data points "
                f"for {ticker!r} (minimum {_MIN_DATA_POINTS} required)."
            )

        logger.info(
            "Received %d closing prices for %s (%s)",
            len(series),
            identifier,
            ticker,
        )

        return TimeSeries(
            name=identifier,
            series=series,
            unit="USD",
            source="yahoo",
            metadata={"ticker": ticker},
        )

    def supports(self, identifier: str) -> bool:
        """Return ``True`` if *identifier* looks like a supported commodity.

        Returns ``True`` if the identifier resolves to a known commodity
        name/alias via :func:`config.resolve_ticker`, or if it looks
        like a raw ticker symbol (contains ``"="`` or ``"."``).
        """
        try:
            resolve_ticker(identifier)
            return True
        except ConfigError:
            # Fall back to checking if it looks like a raw ticker.
            return "=" in identifier or "." in identifier

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_ticker(identifier: str) -> str:
        """Resolve *identifier* to a Yahoo Finance ticker symbol.

        Tries :func:`config.resolve_ticker` first.  If that raises
        :class:`ConfigError`, assumes *identifier* is already a valid
        ticker symbol and returns it as-is.
        """
        try:
            return resolve_ticker(identifier)
        except ConfigError:
            logger.debug(
                "Could not resolve %r as a commodity name; "
                "assuming it is a raw ticker symbol.",
                identifier,
            )
            return identifier
