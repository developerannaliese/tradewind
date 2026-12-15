"""Align two time series to a common date index.

Weather data (daily, every day including weekends) and price data (trading days
only, with holidays) never share the exact same dates. This module handles the
alignment so that every downstream consumer gets clean, matched data.
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from tradewind.errors import AlignmentError, InsufficientDataError
from tradewind.types import AlignedPair, TimeSeries

logger = logging.getLogger(__name__)

_MIN_OBSERVATIONS = 30


def resample(
    series: pd.Series,
    frequency: str,
    method: str = "mean",
) -> pd.Series:
    """Resample a time series to the target frequency.

    Args:
        series:    A pandas Series with a DatetimeIndex.
        frequency: Pandas frequency string (``"W"`` for weekly, ``"M"`` for
                   monthly, etc.).
        method:    Aggregation method — one of ``"mean"``, ``"sum"``,
                   ``"last"``, or ``"first"``.

    Returns:
        A new Series resampled to *frequency* using the specified *method*.

    Raises:
        ValueError: If *method* is not a recognised aggregation name.
    """
    resampler = series.resample(frequency)

    if method == "mean":
        return resampler.mean()
    if method == "sum":
        return resampler.sum()
    if method == "last":
        return resampler.last()
    if method == "first":
        return resampler.first()

    raise ValueError(
        f"Unknown aggregation method {method!r}; "
        f"expected one of 'mean', 'sum', 'last', 'first'"
    )


def align(
    weather: TimeSeries,
    price: TimeSeries,
    frequency: str = "D",
    factors: list[TimeSeries] | None = None,
) -> AlignedPair:
    """Align a weather series and a price series to a shared date index.

    The two series are inner-joined on their dates so that only dates present
    in **both** series are kept.  If *frequency* is ``"W"`` or ``"M"``, each
    series is resampled first (weather by mean, prices by last close) before
    the join.  Any rows that still contain NaN after the join are dropped.

    When *factors* are supplied, the common index is the intersection of
    **all** series (weather + price + every factor).  Factor series are
    resampled using ``"last"`` when their unit contains a currency marker
    (``"USD"``, ``"EUR"``, ``"/"``), and ``"mean"`` otherwise.

    Args:
        weather:   The weather / predictor time series.
        price:     The commodity-price / response time series.
        frequency: Target frequency — ``"D"`` (daily, the default), ``"W"``
                   (weekly), or ``"M"`` (monthly).
        factors:   Optional list of additional time series (other commodity
                   prices, economic indicators, extra weather variables, etc.)
                   to include in the alignment.

    Returns:
        An :class:`~tradewind.types.AlignedPair` with matching indexes and no
        NaN values.

    Raises:
        AlignmentError:        If the series have no overlapping dates or
                               fewer than 30 observations remain after
                               alignment.
        InsufficientDataError: If fewer than 30 observations remain (raised
                               via ``AlignmentError`` which is a subclass of
                               ``DataError``).
    """
    logger.info(
        "Aligning %r (%d obs) with %r (%d obs) at frequency %r",
        weather.name,
        len(weather.series),
        price.name,
        len(price.series),
        frequency,
    )

    weather_s = weather.series.copy()
    price_s = price.series.copy()

    # Copy factor series up-front so we never mutate the caller's data.
    factor_sources: list[TimeSeries] = factors if factors is not None else []
    factor_series: list[pd.Series] = [f.series.copy() for f in factor_sources]

    if factor_sources:
        logger.info(
            "Including %d additional factor(s): %s",
            len(factor_sources),
            ", ".join(f.name for f in factor_sources),
        )

    # --- optional resampling -------------------------------------------
    if frequency in ("W", "M"):
        logger.debug("Resampling weather with mean, price with last")
        weather_s = resample(weather_s, frequency, method="mean")
        price_s = resample(price_s, frequency, method="last")

        for idx, fs in enumerate(factor_series):
            method = _factor_resample_method(factor_sources[idx])
            logger.debug(
                "Resampling factor %r with %s", factor_sources[idx].name, method
            )
            factor_series[idx] = resample(fs, frequency, method=method)

    # --- inner join on dates -------------------------------------------
    common_index = weather_s.index.intersection(price_s.index)

    for fs in factor_series:
        common_index = common_index.intersection(fs.index)

    if common_index.empty:
        raise AlignmentError(
            f"No overlapping dates between {weather.name!r} and {price.name!r}"
            + (
                f" (and {len(factor_sources)} factor(s))"
                if factor_sources
                else ""
            )
        )

    weather_s = weather_s.loc[common_index]
    price_s = price_s.loc[common_index]
    factor_series = [fs.loc[common_index] for fs in factor_series]

    # --- drop NaN rows -------------------------------------------------
    valid_mask = weather_s.notna() & price_s.notna()
    for fs in factor_series:
        valid_mask = valid_mask & fs.notna()

    weather_s = weather_s.loc[valid_mask]
    price_s = price_s.loc[valid_mask]
    factor_series = [fs.loc[valid_mask] for fs in factor_series]

    n_obs = len(weather_s)
    logger.info("%d observations remain after alignment and NaN removal", n_obs)

    if n_obs < _MIN_OBSERVATIONS:
        raise AlignmentError(
            f"Only {n_obs} observations remain after alignment "
            f"(minimum {_MIN_OBSERVATIONS} required)"
        )

    # --- build aligned factor TimeSeries -------------------------------
    aligned_factors: list[TimeSeries] = []
    for src, fs in zip(factor_sources, factor_series):
        aligned_factors.append(
            TimeSeries(
                name=src.name,
                series=fs,
                unit=src.unit,
                source=src.source,
                metadata=src.metadata,
            )
        )

    # --- build AlignedPair ---------------------------------------------
    overlap_start: date = weather_s.index.min().date()
    overlap_end: date = weather_s.index.max().date()

    aligned_weather = TimeSeries(
        name=weather.name,
        series=weather_s,
        unit=weather.unit,
        source=weather.source,
        metadata=weather.metadata,
    )
    aligned_price = TimeSeries(
        name=price.name,
        series=price_s,
        unit=price.unit,
        source=price.source,
        metadata=price.metadata,
    )

    pair = AlignedPair(
        weather=aligned_weather,
        price=aligned_price,
        frequency=frequency,
        overlap_start=overlap_start,
        overlap_end=overlap_end,
        n_observations=n_obs,
        factors=aligned_factors,
    )

    logger.info(
        "Aligned pair: %s – %s, %d observations at %r frequency"
        + (" with %d factor(s)" if aligned_factors else ""),
        overlap_start,
        overlap_end,
        n_obs,
        frequency,
        *([len(aligned_factors)] if aligned_factors else []),
    )

    return pair


def _factor_resample_method(factor: TimeSeries) -> str:
    """Choose a resampling method for a factor series.

    Price-like factors (units containing a currency marker such as ``"USD"``,
    ``"EUR"``, or ``"/"``) are resampled with ``"last"`` (last close), while
    all other factors default to ``"mean"``.
    """
    unit = factor.unit.upper()
    if any(marker in unit for marker in ("USD", "EUR", "GBP", "JPY", "/")):
        return "last"
    return "mean"
