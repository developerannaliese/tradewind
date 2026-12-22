"""Data cleaning utilities for raw time series.

These functions are applied to raw TimeSeries data before alignment.
They handle NaN interpolation, outlier clipping, and stationarity
enforcement so that downstream statistical tests receive clean,
well-behaved inputs.
"""
from __future__ import annotations

import logging

import pandas as pd
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)


def interpolate_nans(
    series: pd.Series,
    method: str = "linear",
    max_gap: int = 5,
) -> pd.Series:
    """Fill NaN gaps up to *max_gap* consecutive days using interpolation.

    Gaps longer than *max_gap* are left as NaN -- they will be dropped
    during alignment rather than papered over with unreliable estimates.

    Parameters
    ----------
    series:
        Input series (not mutated).
    method:
        Interpolation method passed to :meth:`pd.Series.interpolate`.
        Common choices: ``"linear"``, ``"time"``, ``"cubic"``.
    max_gap:
        Maximum number of consecutive NaNs to fill. Gaps exceeding this
        limit are left untouched.

    Returns
    -------
    pd.Series
        A new series with small NaN gaps filled.
    """
    result = series.copy()

    # Identify NaN runs and their lengths so we can honour max_gap.
    is_nan = result.isna()
    nan_groups = is_nan.ne(is_nan.shift()).cumsum()
    gap_sizes = is_nan.groupby(nan_groups).transform("sum")

    # Interpolate everything first, then restore large gaps.
    interpolated = result.interpolate(method=method)

    # Keep interpolated values only where the gap was <= max_gap.
    mask_small_gap = is_nan & (gap_sizes <= max_gap)
    result[mask_small_gap] = interpolated[mask_small_gap]

    n_filled = int(mask_small_gap.sum())
    if n_filled:
        logger.warning("Interpolated %d NaN(s) using method=%r", n_filled, method)

    return result


def clip_outliers(
    series: pd.Series,
    n_sigma: float = 4.0,
) -> pd.Series:
    """Replace values beyond *n_sigma* standard deviations with the boundary.

    Uses a rolling mean and standard deviation (window=252, roughly one
    trading year) so that seasonal patterns are respected.  Falls back to
    the global mean and standard deviation when the series is shorter than
    the rolling window.

    Parameters
    ----------
    series:
        Input series (not mutated).
    n_sigma:
        Number of standard deviations from the mean beyond which a value
        is considered an outlier.

    Returns
    -------
    pd.Series
        A new series with outliers replaced by the nearest boundary value.
    """
    result = series.copy()
    window = 252

    if len(series) >= window:
        rolling_mean = series.rolling(window=window, min_periods=1, center=True).mean()
        rolling_std = series.rolling(window=window, min_periods=1, center=True).std()
    else:
        rolling_mean = pd.Series(series.mean(), index=series.index)
        rolling_std = pd.Series(series.std(), index=series.index)

    upper = rolling_mean + n_sigma * rolling_std
    lower = rolling_mean - n_sigma * rolling_std

    clipped_high = result > upper
    clipped_low = result < lower

    result[clipped_high] = upper[clipped_high]
    result[clipped_low] = lower[clipped_low]

    n_clipped = int(clipped_high.sum() + clipped_low.sum())
    if n_clipped:
        logger.warning(
            "Clipped %d outlier(s) beyond %.1f sigma", n_clipped, n_sigma
        )

    return result


def clean_series(
    series: pd.Series,
    interpolate: bool = True,
    clip: bool = True,
    max_gap: int = 5,
    n_sigma: float = 4.0,
) -> pd.Series:
    """Run the standard cleaning pipeline on a series.

    This is a convenience wrapper that applies NaN interpolation followed
    by outlier clipping.  Each step can be toggled independently.

    The input is never mutated; a cleaned copy is always returned.

    Parameters
    ----------
    series:
        Input series.
    interpolate:
        Whether to fill small NaN gaps via :func:`interpolate_nans`.
    clip:
        Whether to clip outliers via :func:`clip_outliers`.
    max_gap:
        Passed to :func:`interpolate_nans`.
    n_sigma:
        Passed to :func:`clip_outliers`.

    Returns
    -------
    pd.Series
        A cleaned copy of the input series.
    """
    result = series.copy()

    if interpolate:
        result = interpolate_nans(result, max_gap=max_gap)

    if clip:
        result = clip_outliers(result, n_sigma=n_sigma)

    return result


def ensure_stationary(
    series: pd.Series,
    significance: float = 0.05,
    max_diffs: int = 2,
) -> tuple[pd.Series, int]:
    """Test for stationarity and difference the series if needed.

    Uses the Augmented Dickey-Fuller (ADF) test.  If the null hypothesis
    of a unit root cannot be rejected at *significance*, the series is
    first-differenced and re-tested.  This repeats up to *max_diffs*
    times.

    Parameters
    ----------
    series:
        Input series (not mutated).
    significance:
        p-value threshold for the ADF test.
    max_diffs:
        Maximum number of differencing operations to apply.

    Returns
    -------
    tuple[pd.Series, int]
        ``(stationary_series, n_diffs)`` where *n_diffs* is the number
        of times the series was differenced (0 if already stationary).
    """
    result = series.copy()
    n_diffs = 0

    for _ in range(max_diffs + 1):
        if len(result.dropna()) < 20:
            break
        adf_stat, p_value, *_ = adfuller(
            result.dropna(), autolag="AIC", result_object=False,
        )
        if p_value < significance:
            # Stationary -- we're done.
            if n_diffs > 0:
                logger.info(
                    "Series %r is stationary after %d differencing(s) "
                    "(ADF p=%.4f)",
                    series.name, n_diffs, p_value,
                )
            return result, n_diffs

        if n_diffs >= max_diffs:
            break

        # Difference and try again.
        result = result.diff().dropna()
        n_diffs += 1

    logger.warning(
        "Series %r remains non-stationary after %d differencing(s) "
        "(ADF p=%.4f). Granger causality and other tests that assume "
        "stationarity may produce spurious results.",
        series.name, n_diffs, p_value,
    )
    return result, n_diffs
