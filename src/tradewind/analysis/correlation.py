"""Correlation-based statistical tests for weather-price relationships.

This module provides three progressively more sophisticated correlation tests:

1. **PearsonCorrelation** -- linear relationship strength (parametric).
2. **SpearmanCorrelation** -- monotonic relationship strength (rank-based, robust).
3. **LaggedCrossCorrelation** -- finds the optimal delay between weather events
   and price movements by scanning correlations across multiple lags.

All three satisfy the :class:`~tradewind.analysis.protocols.StatisticalTest`
protocol and produce :class:`~tradewind.types.TestResult` instances that feed
directly into the tradewind validation and reporting pipeline.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from tradewind.types import AlignedPair, TestResult, p_value_to_confidence


# ---------------------------------------------------------------------------
# Pearson correlation
# ---------------------------------------------------------------------------


class PearsonCorrelation:
    """Pearson product-moment correlation coefficient.

    Measures the **linear** relationship between two continuous variables.

    Math
    ----
    Given paired observations (x_i, y_i) for i = 1..n:

        r = Σ[(x_i - x̄)(y_i - ȳ)] / sqrt[Σ(x_i - x̄)² · Σ(y_i - ȳ)²]

    r ranges from -1 (perfect negative linear relationship) through 0 (no
    linear relationship) to +1 (perfect positive linear relationship).

    The two-sided p-value tests the null hypothesis H₀: ρ = 0 (no linear
    correlation in the population) against H₁: ρ ≠ 0, using a t-distribution
    with n - 2 degrees of freedom.

    Why this test
    -------------
    Pearson is the natural first check for weather-price signals.  Many
    commodity relationships (e.g. temperature vs natural gas demand) are
    approximately linear over typical ranges.  When the relationship is
    linear and the data are roughly bivariate-normal, Pearson is the most
    powerful test available.  Its limitation is that it misses non-linear
    or non-monotonic patterns entirely.
    """

    @property
    def name(self) -> str:
        return "pearson"

    @property
    def description(self) -> str:
        return "Pearson correlation measuring linear relationship strength."

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Compute Pearson r between aligned weather and price series.

        Returns
        -------
        TestResult where:
            statistic   = Pearson r  (in [-1, 1])
            p_value     = two-sided p from scipy
            effect_size = |r|  (absolute correlation strength)
            details     = {"r": r, "n": number of observations}
        """
        weather = pair.weather.series.values
        price = pair.price.series.values

        r, p = stats.pearsonr(weather, price)
        effect = abs(r)

        return TestResult(
            test_name=self.name,
            statistic=float(r),
            p_value=float(p),
            confidence=p_value_to_confidence(p, effect_size=effect),
            effect_size=effect,
            details={"r": float(r), "n": pair.n_observations},
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """Pearson requires at least ~30 observations for the CLT-based
        p-value approximation to be reliable."""
        return 30


# ---------------------------------------------------------------------------
# Spearman rank correlation
# ---------------------------------------------------------------------------


class SpearmanCorrelation:
    """Spearman rank-order correlation coefficient.

    Measures the **monotonic** (not just linear) relationship between two
    variables by computing Pearson r on the rank-transformed data.

    Math
    ----
    1. Replace each observation with its rank within its own series.
    2. Compute Pearson r on the ranks:

        ρ_s = Pearson_r(rank(x), rank(y))

    For data without ties this simplifies to:

        ρ_s = 1 - 6·Σd_i² / [n(n² - 1)]

    where d_i is the difference between the ranks of x_i and y_i.

    ρ_s ranges from -1 to +1 with the same interpretation as Pearson r,
    but applied to the monotonic (order-preserving) relationship rather than
    the strictly linear one.

    Why this test
    -------------
    Weather-price relationships are often monotonic but not linear.  For
    example, crop yield may decline sharply once temperature exceeds a
    threshold, creating a non-linear but still monotonic pattern.  Spearman
    captures these relationships.  It is also robust to outliers because
    extreme values are compressed to their ranks, making it a safer default
    when the data distribution is unknown or heavy-tailed.
    """

    @property
    def name(self) -> str:
        return "spearman"

    @property
    def description(self) -> str:
        return (
            "Spearman rank correlation capturing monotonic relationships, "
            "robust to outliers."
        )

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Compute Spearman ρ between aligned weather and price series.

        Returns
        -------
        TestResult where:
            statistic   = Spearman ρ  (in [-1, 1])
            p_value     = two-sided p from scipy
            effect_size = |ρ|
            details     = {"rho": ρ, "n": number of observations}
        """
        weather = pair.weather.series.values
        price = pair.price.series.values

        rho, p = stats.spearmanr(weather, price)
        effect = abs(float(rho))

        return TestResult(
            test_name=self.name,
            statistic=float(rho),
            p_value=float(p),
            confidence=p_value_to_confidence(p, effect_size=effect),
            effect_size=effect,
            details={"rho": float(rho), "n": pair.n_observations},
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """Spearman requires at least ~30 observations for reliable
        asymptotic p-value estimation."""
        return 30


# ---------------------------------------------------------------------------
# Lagged cross-correlation
# ---------------------------------------------------------------------------


class LaggedCrossCorrelation:
    """Cross-correlation at multiple lags to find the optimal delay.

    This is the most important correlation test for weather-commodity signals
    because weather events typically precede price movements by days or weeks.
    A drought today does not move corn futures today -- it moves them once
    crop reports, yield estimates, and market sentiment propagate.

    Math
    ----
    For each integer lag k in [0, max_lag]:

    1. Shift the weather series forward by k periods (so weather at time t
       is compared with price at time t + k).
    2. Compute Pearson r(weather[:-k], price[k:]) and its p-value.

    The lag k* with the highest |r| is reported as the optimal lag, and
    its r and p-value become the test's primary output.

    At lag 0 the full overlapping series are used (no shift).

    Why this test
    -------------
    Without lag analysis, a genuinely predictive weather signal might show
    near-zero contemporaneous correlation and be dismissed.  Lag scanning
    reveals the *delay* between cause and effect, which is essential for
    building tradable signals: if temperature anomalies predict wheat prices
    with a 14-day lag, a trader has a 14-day window to position before the
    price moves.

    The ``details`` dict includes correlations at every lag so that
    downstream analysis can inspect the full correlation profile -- e.g. to
    check whether the peak is sharp (a single dominant lag) or broad
    (persistent influence over many lags).
    """

    #: Default maximum lag to scan when not overridden via kwargs.
    DEFAULT_MAX_LAG: int = 30

    @property
    def name(self) -> str:
        return "lagged_cross_correlation"

    @property
    def description(self) -> str:
        return (
            "Cross-correlation at multiple lags to find the optimal delay "
            "between weather events and price movements."
        )

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Scan lags 0..max_lag and report the lag with strongest correlation.

        Parameters
        ----------
        pair : AlignedPair
            Aligned weather and price data.
        **kwargs
            max_lag : int
                Maximum number of periods to shift (default 30).

        Returns
        -------
        TestResult where:
            statistic    = Pearson r at the optimal lag
            p_value      = p-value at the optimal lag
            effect_size  = |r| at the optimal lag
            optimal_lag  = the lag (in periods) with highest |r|
            details      = {
                "max_lag": max_lag used,
                "lag_correlations": {lag: r, ...} for every scanned lag,
                "lag_pvalues": {lag: p, ...} for every scanned lag,
                "n_per_lag": {lag: n, ...} observations used at each lag,
            }
        """
        max_lag = int(kwargs.get("max_lag", self.DEFAULT_MAX_LAG))

        weather = pair.weather.series.values
        price = pair.price.series.values
        n = len(weather)

        lag_correlations: dict[int, float] = {}
        lag_pvalues: dict[int, float] = {}
        n_per_lag: dict[int, int] = {}

        best_lag = 0
        best_abs_r = -1.0
        best_r = 0.0
        best_p = 1.0

        for lag in range(0, max_lag + 1):
            if lag == 0:
                w = weather
                p_arr = price
            else:
                # Weather at time t compared with price at time t + lag.
                # Shift weather forward => weather[:-lag] aligns with price[lag:].
                w = weather[: n - lag]
                p_arr = price[lag:]

            if len(w) < 3:
                # Not enough data for a meaningful correlation at this lag.
                break

            r, p = stats.pearsonr(w, p_arr)
            r_float = float(r)
            p_float = float(p)

            lag_correlations[lag] = r_float
            lag_pvalues[lag] = p_float
            n_per_lag[lag] = len(w)

            if abs(r_float) > best_abs_r:
                best_abs_r = abs(r_float)
                best_r = r_float
                best_p = p_float
                best_lag = lag

        effect = abs(best_r)

        # Bonferroni correction for scanning multiple lags: multiply the
        # best single-lag p-value by the number of lags tested.  This
        # prevents the test from inflating significance when it cherry-picks
        # the best lag from a large scan.
        n_lags_tested = len(lag_correlations)
        corrected_p = min(best_p * n_lags_tested, 1.0)

        return TestResult(
            test_name=self.name,
            statistic=best_r,
            p_value=corrected_p,
            confidence=p_value_to_confidence(corrected_p, effect_size=effect),
            effect_size=effect,
            optimal_lag=best_lag,
            details={
                "max_lag": max_lag,
                "n_lags_tested": n_lags_tested,
                "uncorrected_p_value": best_p,
                "lag_correlations": lag_correlations,
                "lag_pvalues": lag_pvalues,
                "n_per_lag": n_per_lag,
            },
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """Need enough data so that even at max_lag, there are still ~30
        observations remaining for a reliable Pearson correlation."""
        return self.DEFAULT_MAX_LAG + 30
