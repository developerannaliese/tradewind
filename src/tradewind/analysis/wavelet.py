"""Wavelet decomposition analysis for weather-price relationships.

This module uses discrete wavelet transforms to decompose weather and price
series into components at different **timescales** (daily noise, weekly trends,
monthly cycles, seasonal patterns) and measures the correlation between the
two series at each timescale independently.

The key insight: maybe daily temperature fluctuations do not predict daily
coffee prices, but the **30-day temperature trend** does.  Wavelet
decomposition reveals *at which timescale* the weather-price relationship
is strongest, information that neither time-domain correlation nor
frequency-domain coherence provides as directly.

Provides:

1. **WaveletDecomposition** -- multi-level DWT decomposition with per-level
   correlation analysis.

Satisfies the :class:`~tradewind.analysis.protocols.StatisticalTest` protocol
and produces :class:`~tradewind.types.TestResult` instances.

.. note::

   This module requires **PyWavelets** (``pywt``), which is an optional
   dependency.  Install it with::

       pip install tradewind[wavelet]

   If PyWavelets is not installed, calling ``WaveletDecomposition.run()``
   raises a :class:`~tradewind.errors.TestError` with installation
   instructions.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import stats

from tradewind.errors import InsufficientDataError, TestError
from tradewind.types import AlignedPair, TestResult, p_value_to_confidence

logger = logging.getLogger(__name__)

# PyWavelets is an optional dependency.  We defer the import and handle
# its absence gracefully at runtime.
try:
    import pywt

    _PYWT_AVAILABLE = True
except ImportError:
    _PYWT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Wavelet decomposition
# ---------------------------------------------------------------------------


class WaveletDecomposition:
    """Discrete wavelet transform decomposition with per-level correlation.

    Math
    ----
    The discrete wavelet transform (DWT) decomposes a signal into a set of
    **approximation coefficients** (low-frequency trend) and **detail
    coefficients** at each level (high-frequency fluctuations at that
    timescale):

        signal = A_L + D_L + D_{L-1} + ... + D_1

    where:
    - A_L is the coarsest approximation (the long-term trend),
    - D_k captures oscillations at timescale ~2^k samples (for dyadic
      wavelets like Daubechies).

    For daily data with Daubechies-4 (db4) wavelets:
    - Level 1 detail coefficients (D_1): ~2-day fluctuations (daily noise).
    - Level 2 (D_2): ~4-day fluctuations.
    - Level 3 (D_3): ~8-day fluctuations (weekly-ish).
    - Level 4 (D_4): ~16-day fluctuations (bi-weekly).
    - Level 5 (D_5): ~32-day fluctuations (monthly-ish).
    - Level 6 (D_6): ~64-day fluctuations (bi-monthly).
    - Level 7 (D_7): ~128-day fluctuations (quarterly-ish).

    At each level k, we compute the **Pearson correlation** between the
    weather detail coefficients and the price detail coefficients.  The level
    with the strongest absolute correlation tells us the timescale at which
    weather most strongly predicts price.

    Interpretation
    --------------
    Suppose level 5 (~32-day cycles) has the highest correlation between
    weather and price detail coefficients.  This means: monthly temperature
    trends explain monthly price movements, even though the daily or weekly
    relationship may be noisy and weak.

    This is directly actionable: a trader should focus on 30-day weather
    forecasts (not daily) when positioning in that commodity.

    Why this test
    -------------
    Correlation and regression measure the overall relationship, spectral
    analysis finds shared cycles, but wavelet decomposition localizes the
    relationship to **specific timescales**.  It answers the question: "Is it
    daily weather noise, weekly patterns, monthly trends, or seasonal cycles
    that drive the price?"  This granularity is essential for choosing the
    right forecast horizon and trading frequency.

    Configuration
    -------------
    Uses ``db4`` (Daubechies 4-tap) wavelet by default, with the maximum
    decomposition level determined by the data length.  The Daubechies
    family provides a good balance between time and frequency localization,
    and 4 taps is smooth enough for financial and meteorological data
    without being overly long.
    """

    #: Default wavelet family.
    DEFAULT_WAVELET: str = "db4"

    @property
    def name(self) -> str:
        return "wavelet_decomposition"

    @property
    def description(self) -> str:
        return (
            "Wavelet decomposition identifying the timescale at which "
            "weather and price are most strongly correlated."
        )

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Decompose both series with DWT and correlate at each level.

        Parameters
        ----------
        pair : AlignedPair
            Aligned weather and price data.
        **kwargs
            wavelet : str
                Wavelet family name (default ``'db4'``).
            level : int | None
                Maximum decomposition level.  If None, uses
                ``pywt.dwt_max_level(len(data), wavelet)``.

        Returns
        -------
        TestResult where:
            statistic   = maximum absolute correlation across all
                          decomposition levels
            p_value     = p-value from ``scipy.stats.pearsonr`` at the
                          level with maximum correlation
            effect_size = maximum absolute correlation (same as statistic)
            optimal_lag = approximate timescale in days at the best level
                          (2^level for dyadic wavelets)
            details     = {
                "wavelet":           str,
                "max_level":         int,
                "level_names":       list[str],
                "timescales_days":   list[int],
                "correlations":      list[float],
                "p_values":          list[float],
                "best_level":        int,
                "best_level_name":   str,
            }

        Raises
        ------
        TestError
            If PyWavelets is not installed or the decomposition fails.
        InsufficientDataError
            If fewer than 128 observations are available.
        """
        if not _PYWT_AVAILABLE:
            raise TestError(
                "WaveletDecomposition requires PyWavelets, which is not "
                "installed.  Install it with: pip install tradewind[wavelet]"
            )

        n = pair.n_observations
        if n < self.minimum_observations():
            raise InsufficientDataError(
                f"WaveletDecomposition requires at least "
                f"{self.minimum_observations()} observations, got {n}."
            )

        wavelet = str(kwargs.get("wavelet", self.DEFAULT_WAVELET))
        level_arg = kwargs.get("level", None)

        weather = pair.weather.series.values.astype(float)
        price = pair.price.series.values.astype(float)

        # Determine the maximum decomposition level.
        max_level = (
            int(level_arg)
            if level_arg is not None
            else pywt.dwt_max_level(len(weather), wavelet)
        )
        if max_level < 1:
            raise TestError(
                f"Data length ({n}) is too short for wavelet '{wavelet}' "
                f"to produce even one decomposition level."
            )

        logger.info(
            "Running wavelet decomposition: %s vs %s  (n=%d, wavelet=%s, "
            "max_level=%d)",
            pair.weather.name,
            pair.price.name,
            n,
            wavelet,
            max_level,
        )

        # ----- Decompose both series -----
        try:
            weather_coeffs = pywt.wavedec(weather, wavelet, level=max_level)
            price_coeffs = pywt.wavedec(price, wavelet, level=max_level)
        except Exception as exc:
            raise TestError(
                f"Wavelet decomposition failed: {exc}"
            ) from exc

        # weather_coeffs[0] = approximation at the coarsest level (A_L)
        # weather_coeffs[1] = detail at coarsest level (D_L)
        # weather_coeffs[2] = D_{L-1}
        # ...
        # weather_coeffs[L] = D_1 (finest detail)

        # ----- Correlate detail coefficients at each level -----
        level_names: list[str] = []
        timescales: list[int] = []
        correlations: list[float] = []
        p_values: list[float] = []

        best_level = 0
        best_abs_corr = -1.0
        best_corr = 0.0
        best_p = 1.0

        # Detail coefficients are at indices 1..max_level in the wavedec output.
        # Index 1 corresponds to level max_level (coarsest detail),
        # index k corresponds to level (max_level - k + 1).
        for idx in range(1, len(weather_coeffs)):
            level_num = max_level - idx + 1
            w_detail = weather_coeffs[idx]
            p_detail = price_coeffs[idx]

            # The detail coefficient arrays must have the same length.
            min_len = min(len(w_detail), len(p_detail))
            if min_len < 3:
                # Not enough coefficients for a meaningful correlation.
                continue

            w_detail = w_detail[:min_len]
            p_detail = p_detail[:min_len]

            r, p = stats.pearsonr(w_detail, p_detail)
            r_float = float(r)
            p_float = float(p)

            timescale = 2 ** level_num
            level_name = f"D{level_num} (~{timescale} days)"

            level_names.append(level_name)
            timescales.append(timescale)
            correlations.append(r_float)
            p_values.append(p_float)

            if abs(r_float) > best_abs_corr:
                best_abs_corr = abs(r_float)
                best_corr = r_float
                best_p = p_float
                best_level = level_num

        if not correlations:
            raise TestError(
                "Wavelet decomposition produced no levels with enough "
                "coefficients to compute correlations."
            )

        best_timescale = 2 ** best_level
        best_level_name = f"D{best_level} (~{best_timescale} days)"

        logger.info(
            "WaveletDecomposition result: best_level=%s, corr=%.4f, p=%.6f, "
            "timescale=%d days",
            best_level_name,
            best_corr,
            best_p,
            best_timescale,
        )

        return TestResult(
            test_name=self.name,
            statistic=best_abs_corr,
            p_value=best_p,
            confidence=p_value_to_confidence(best_p, effect_size=best_abs_corr),
            effect_size=best_abs_corr,
            optimal_lag=best_timescale,
            details={
                "wavelet": wavelet,
                "max_level": max_level,
                "level_names": level_names,
                "timescales_days": timescales,
                "correlations": correlations,
                "p_values": p_values,
                "best_level": best_level,
                "best_level_name": best_level_name,
            },
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """Wavelet decomposition needs enough data for multiple
        decomposition levels to be meaningful.  128 observations
        (~4 months of daily data) allows up to 6-7 levels with db4,
        reaching timescales of ~128 days."""
        return 128
