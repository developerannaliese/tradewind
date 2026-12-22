"""Granger causality test for weather-price predictive relationships.

Granger causality tests whether past values of the weather series contain
information that helps predict future values of the price series, beyond
what past prices alone can predict. It does NOT prove true causation --
it tests predictive precedence.

The test fits two autoregressive models:
  1. Restricted:  price_t = a1*price_{t-1} + ... + ap*price_{t-p} + error
  2. Unrestricted: price_t = a1*price_{t-1} + ... + b1*weather_{t-1} + ... + error

If the unrestricted model is significantly better (F-test), weather
Granger-causes price.
"""
from __future__ import annotations

import logging

import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests

from tradewind.types import AlignedPair, Confidence, TestResult, p_value_to_confidence

logger = logging.getLogger(__name__)


class GrangerCausality:
    """Granger causality test for predictive precedence.

    Tests whether lagged values of the weather series improve a linear
    autoregressive forecast of the price series.  The null hypothesis is
    that weather does *not* Granger-cause price (i.e., the coefficients on
    lagged weather terms are jointly zero).

    The test is run at every lag order from 1 to ``max_lag``.  The lag with
    the smallest p-value is reported as the optimal lag, and its F-statistic
    and p-value become the headline result.

    Parameters
    ----------
    max_lag : int
        Maximum lag order to test.  Passed via ``**kwargs`` to :meth:`run`;
        defaults to 30.

    Notes
    -----
    ``statsmodels.tsa.stattools.grangercausalitytests`` expects a 2-D array
    where column 0 is the **response** (price) and column 1 is the
    **predictor** (weather).  The function returns a dict keyed by lag order,
    where each value contains several test variants.  We use the ``ssr_ftest``
    (sum-of-squared-residuals F-test) because it is the standard parametric
    version of the Granger test.

    Limitations
    -----------
    - Assumes stationarity.  Non-stationary series should be differenced
      before testing.
    - Captures only *linear* predictive relationships.  For non-linear
      dependencies, see :class:`~tradewind.analysis.information.TransferEntropy`.
    """

    @property
    def name(self) -> str:
        """Short identifier for this test."""
        return "granger_causality"

    @property
    def description(self) -> str:
        """One-line description of what this test measures."""
        return (
            "Tests whether past weather values help predict future prices "
            "beyond what past prices alone can predict (linear F-test)."
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """Minimum data points needed for this test to be valid.

        The Granger test at lag *p* consumes *p* observations for the
        autoregressive terms.  We require at least 30 additional
        observations so the F-test has reasonable power.

        Parameters
        ----------
        **kwargs:
            Accepts ``max_lag`` (default 30) to match the run signature.

        Returns
        -------
        int
            ``max_lag + 30``.
        """
        max_lag = int(kwargs.get("max_lag", 30))  # type: ignore[arg-type]
        return max_lag + 30

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Run the Granger causality test on an aligned weather-price pair.

        Parameters
        ----------
        pair:
            Aligned weather (predictor) and price (response) series.
        **kwargs:
            ``max_lag`` (int, default 30): maximum lag order to evaluate.

        Returns
        -------
        TestResult
            Contains the F-statistic and p-value at the optimal lag,
            along with per-lag details.
        """
        max_lag: int = int(kwargs.get("max_lag", 30))  # type: ignore[arg-type]

        weather = pair.weather.series.values
        price = pair.price.series.values

        # grangercausalitytests expects (n, 2) with col 0 = response, col 1 = predictor
        data = np.column_stack([price, weather])

        n_obs = len(data)
        min_obs = self.minimum_observations(max_lag=max_lag)
        if n_obs < min_obs:
            logger.warning(
                "Granger test requires at least %d observations, got %d",
                min_obs,
                n_obs,
            )
            return TestResult(
                test_name=self.name,
                statistic=0.0,
                p_value=1.0,
                confidence=Confidence.NONE,
                effect_size=None,
                optimal_lag=None,
                details={"error": f"Insufficient observations: {n_obs} < {min_obs}"},
            )

        try:
            results = grangercausalitytests(data, maxlag=max_lag)
        except Exception as exc:
            logger.error(
                "Granger causality test failed: %s: %s",
                type(exc).__name__,
                exc,
            )
            return TestResult(
                test_name=self.name,
                statistic=0.0,
                p_value=1.0,
                confidence=Confidence.NONE,
                effect_size=None,
                optimal_lag=None,
                details={"error": f"{type(exc).__name__}: {exc}"},
            )

        # Extract F-test results for each lag.
        # results[lag] is a tuple (test_dict, [ols_restricted, ols_unrestricted]).
        # test_dict['ssr_ftest'] is a tuple (F_stat, p_value, df_denom, df_num).
        best_lag: int = 1
        best_p: float = 1.0
        best_f: float = 0.0
        lag_details: dict[int, dict[str, float]] = {}

        for lag in range(1, max_lag + 1):
            lag_result = results[lag]
            test_dict = lag_result[0]
            f_stat, p_value, df_denom, df_num = test_dict["ssr_ftest"]

            lag_details[lag] = {
                "f_statistic": float(f_stat),
                "p_value": float(p_value),
                "df_denom": float(df_denom),
                "df_num": float(df_num),
            }

            if p_value < best_p:
                best_p = float(p_value)
                best_f = float(f_stat)
                best_lag = lag

        # Bonferroni correction for scanning multiple lags: multiply the
        # best single-lag p-value by the number of lags tested.
        n_lags_tested = len(lag_details)
        corrected_p = min(best_p * n_lags_tested, 1.0)

        logger.info(
            "Granger causality: best lag=%d, F=%.4f, p=%.6f (corrected=%.6f, %d lags)",
            best_lag,
            best_f,
            best_p,
            corrected_p,
            n_lags_tested,
        )

        confidence = p_value_to_confidence(corrected_p)

        return TestResult(
            test_name=self.name,
            statistic=best_f,
            p_value=corrected_p,
            confidence=confidence,
            effect_size=None,
            optimal_lag=best_lag,
            details={
                "max_lag_tested": max_lag,
                "n_lags_tested": n_lags_tested,
                "uncorrected_p_value": best_p,
                "lag_results": lag_details,
            },
        )
