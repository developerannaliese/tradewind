"""Linear and multiple regression tests for weather-price relationships.

This module provides two OLS regression tests:

1. **LinearRegression** -- simple OLS regressing price on a single weather
   variable.  Answers the question: "for every 1-unit change in weather,
   how much does price change?"

2. **MultipleRegression** -- multiple OLS regressing price on the primary
   weather variable plus optional additional regressors (e.g. rainfall,
   humidity).  Answers the question: "how much of price variance does the
   *combination* of weather variables explain?"

Both satisfy the :class:`~tradewind.analysis.protocols.StatisticalTest`
protocol and produce :class:`~tradewind.types.TestResult` instances that feed
directly into the tradewind validation and reporting pipeline.
"""
from __future__ import annotations

import logging

import pandas as pd
import statsmodels.api as sm

from tradewind.errors import InsufficientDataError, TestError
from tradewind.types import AlignedPair, TestResult, p_value_to_confidence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Simple linear regression
# ---------------------------------------------------------------------------


class LinearRegression:
    """Ordinary Least Squares regression of price on a single weather variable.

    Math
    ----
    Fits the model:

        price_i = beta_0 + beta_1 * weather_i + epsilon_i

    where beta_0 is the intercept, beta_1 is the slope, and epsilon_i is the
    residual error.

    Interpretation:

    * **beta_1** (the slope): for every 1-unit change in the weather variable,
      the price changes by beta_1 units on average, holding all else constant.
      A positive beta_1 means higher weather values are associated with higher
      prices; a negative beta_1 means the opposite.

    * **R-squared**: the fraction of price variance that the weather variable
      explains.  An R-squared of 0.25 means 25% of the day-to-day variation in
      price can be attributed to variation in the weather variable.  The
      remaining 75% is driven by factors the model does not capture.

    * **F-statistic**: tests the null hypothesis that all coefficients (except
      the intercept) are zero -- i.e. that the weather variable has *no*
      linear predictive power.  A large F with a small p-value rejects this
      null and supports the existence of a linear relationship.

    Why this test
    -------------
    Regression goes beyond correlation by quantifying the *magnitude* and
    *direction* of the relationship in interpretable units.  Knowing that
    temperature and natural-gas price have r = 0.6 is useful; knowing that
    each 1 degree F drop in temperature raises gas price by $0.12/MMBtu is
    actionable.
    """

    @property
    def name(self) -> str:
        return "linear_regression"

    @property
    def description(self) -> str:
        return (
            "OLS regression of price on weather, reporting how much price "
            "changes per unit change in weather."
        )

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Fit a simple OLS model: price ~ weather.

        If ``pair.factors`` contains additional variables, the result also
        reports how much variance weather explains alone versus with factors
        (via ``details["weather_only_r_squared"]`` and
        ``details["factors_used"]``).

        Parameters
        ----------
        pair : AlignedPair
            Aligned weather and price data.

        Returns
        -------
        TestResult where:
            statistic   = F-statistic from the overall model
            p_value     = p-value of the F-test (model.f_pvalue)
            effect_size = R-squared
            details     = {
                "coefficients": {name: value, ...},
                "std_errors":   {name: value, ...},
                "t_stats":      {name: value, ...},
                "t_pvalues":    {name: value, ...},
                "r_squared":    float,
                "adj_r_squared": float,
                "n_observations": int,
                "summary":       str  (full statsmodels summary),
                "factors_used":  list[str]  (names of factors from pair),
                "weather_only_r_squared": float | None,
            }

        Raises
        ------
        InsufficientDataError
            If the pair has fewer than ``minimum_observations()`` data points.
        TestError
            If the OLS fit fails for any reason.
        """
        n = pair.n_observations
        if n < self.minimum_observations():
            raise InsufficientDataError(
                f"LinearRegression requires at least {self.minimum_observations()} "
                f"observations, got {n}."
            )

        weather = pair.weather.series.values.astype(float)
        price = pair.price.series.values.astype(float)

        logger.info(
            "Fitting linear regression: %s ~ %s  (n=%d)",
            pair.price.name,
            pair.weather.name,
            n,
        )

        try:
            X = sm.add_constant(weather)
            model = sm.OLS(price, X).fit()
        except Exception as exc:
            raise TestError(
                f"OLS fit failed for {pair.weather.name} -> {pair.price.name}: {exc}"
            ) from exc

        f_stat = float(model.fvalue)
        f_pvalue = float(model.f_pvalue)
        r_squared = float(model.rsquared)

        # Build human-readable coefficient names.
        coef_names = ["const", pair.weather.name or "weather"]
        coefficients = {
            name: float(val) for name, val in zip(coef_names, model.params, strict=False)
        }
        std_errors = {
            name: float(val) for name, val in zip(coef_names, model.bse, strict=False)
        }
        t_stats = {
            name: float(val) for name, val in zip(coef_names, model.tvalues, strict=False)
        }
        t_pvalues = {
            name: float(val) for name, val in zip(coef_names, model.pvalues, strict=False)
        }

        # -- Compare weather-only vs weather+factors R-squared -------------
        factor_names: list[str] = [f.name for f in pair.factors]
        weather_only_r_squared: float | None = None

        if pair.factors:
            # The model above is weather-only; record its R-squared.
            weather_only_r_squared = r_squared
            logger.info(
                "Weather-only R2=%.4f; %d factor(s) available: %s",
                weather_only_r_squared,
                len(pair.factors),
                ", ".join(factor_names),
            )

        logger.info(
            "LinearRegression result: F=%.4f, p=%.6f, R2=%.4f",
            f_stat,
            f_pvalue,
            r_squared,
        )

        return TestResult(
            test_name=self.name,
            statistic=f_stat,
            p_value=f_pvalue,
            confidence=p_value_to_confidence(f_pvalue, effect_size=r_squared),
            effect_size=r_squared,
            details={
                "coefficients": coefficients,
                "std_errors": std_errors,
                "t_stats": t_stats,
                "t_pvalues": t_pvalues,
                "r_squared": r_squared,
                "adj_r_squared": float(model.rsquared_adj),
                "n_observations": n,
                "summary": str(model.summary()),
                "factors_used": factor_names,
                "weather_only_r_squared": weather_only_r_squared,
            },
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """OLS requires at least ~30 observations for the asymptotic
        properties of the estimators to hold reasonably well."""
        return 30


# ---------------------------------------------------------------------------
# Multiple regression
# ---------------------------------------------------------------------------


class MultipleRegression:
    """OLS regression of price on multiple weather variables simultaneously.

    Math
    ----
    Fits the model:

        price_i = beta_0 + beta_1 * weather1_i + beta_2 * weather2_i + ... + epsilon_i

    This is the natural extension of LinearRegression to multiple predictors.
    It answers a different question: how much of the price variance does the
    **combination** of temperature, rainfall, humidity, etc. explain together?

    Interpretation:

    * **R-squared**: the fraction of price variance explained by *all*
      weather variables jointly.  If temperature alone explains 15% and
      rainfall alone explains 10%, the combination might explain 22%
      (they overlap) or 25% (they capture different aspects).  R-squared
      from multiple regression tells you the actual combined explanatory
      power after accounting for the correlations between the predictors
      themselves.

    * **Each beta_k**: the partial effect of weather variable k on price,
      *holding all other weather variables constant*.  This is crucial for
      disentangling correlated predictors.  Temperature and humidity are
      correlated; multiple regression teases apart each one's independent
      contribution.

    * **F-statistic**: tests whether *any* of the weather variables have
      explanatory power.  The null hypothesis is that all betas (except the
      intercept) are simultaneously zero.

    Why this test
    -------------
    Commodity prices are rarely driven by a single weather factor.  Corn
    yields depend on temperature, rainfall, soil moisture, and growing-degree
    days.  Multiple regression lets you model these jointly, avoiding the
    omitted-variable bias that plagues simple regressions.
    """

    @property
    def name(self) -> str:
        return "multiple_regression"

    @property
    def description(self) -> str:
        return (
            "OLS regression of price on multiple weather variables, measuring "
            "the combined explanatory power of temperature, rainfall, humidity, etc."
        )

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Fit multiple OLS: price ~ weather + factors + additional series.

        Factors attached to the ``AlignedPair`` (via ``pair.factors``) are
        automatically included as regressors.  Any ``additional_series``
        passed through *kwargs* are appended after the factors, preserving
        backward compatibility.

        The full design matrix is therefore:

        1. ``pair.weather.series`` (always the primary predictor)
        2. Each factor's ``.series`` from ``pair.factors``
        3. Any extra ``pd.Series`` from ``kwargs["additional_series"]``

        Parameters
        ----------
        pair : AlignedPair
            Aligned weather (primary predictor) and price data.  If
            ``pair.factors`` is non-empty, those series are included as
            additional regressors automatically.
        **kwargs
            additional_series : list[pd.Series]
                Extra variables to include as regressors beyond
                ``pair.factors``.  Each Series must share the same
                DatetimeIndex as the pair.  If empty or absent, only the
                weather variable and pair.factors are used.

        Returns
        -------
        TestResult where:
            statistic   = F-statistic from the overall model
            p_value     = p-value of the F-test (model.f_pvalue)
            effect_size = R-squared
            details     = {
                "coefficients": {name: value, ...},
                "std_errors":   {name: value, ...},
                "t_stats":      {name: value, ...},
                "t_pvalues":    {name: value, ...},
                "r_squared":    float,
                "adj_r_squared": float,
                "n_observations": int,
                "n_predictors":  int,
                "summary":       str,
                "factors_used":  list[str],
            }

        Raises
        ------
        InsufficientDataError
            If the pair has fewer than ``minimum_observations()`` data points.
        TestError
            If the OLS fit fails (e.g. perfect multicollinearity).
        """
        n = pair.n_observations
        if n < self.minimum_observations():
            raise InsufficientDataError(
                f"MultipleRegression requires at least {self.minimum_observations()} "
                f"observations, got {n}."
            )

        additional_series: list[pd.Series] = list(
            kwargs.get("additional_series", [])  # type: ignore[arg-type]
        )

        # Build the design matrix.
        weather_col = pair.weather.series.values.astype(float)
        columns = {pair.weather.name or "weather": weather_col}

        # -- Include factors from the AlignedPair --------------------------
        factor_names: list[str] = []
        for factor in pair.factors:
            col_name = factor.name or f"factor_{len(factor_names)}"
            columns[col_name] = factor.series.values.astype(float)
            factor_names.append(col_name)

        # -- Include any additional_series from kwargs (backward compat) ---
        for idx, extra in enumerate(additional_series):
            col_name = getattr(extra, "name", None) or f"extra_{idx}"
            # Align to the pair's index -- caller is responsible for ensuring
            # the index matches, but we reindex defensively.
            aligned = extra.reindex(pair.weather.series.index)
            if aligned.isna().any():
                raise TestError(
                    f"Additional series '{col_name}' has NaN values after "
                    f"alignment to the pair's index.  Ensure all series share "
                    f"the same DatetimeIndex."
                )
            columns[col_name] = aligned.values.astype(float)

        X_df = pd.DataFrame(columns, index=pair.weather.series.index)
        X = sm.add_constant(X_df.values)
        price = pair.price.series.values.astype(float)

        n_predictors = X_df.shape[1]
        coef_names = ["const"] + list(X_df.columns)

        logger.info(
            "Fitting multiple regression: %s ~ %s  (n=%d, predictors=%d)",
            pair.price.name,
            " + ".join(X_df.columns),
            n,
            n_predictors,
        )

        try:
            model = sm.OLS(price, X).fit()
        except Exception as exc:
            raise TestError(
                f"Multiple OLS fit failed: {exc}"
            ) from exc

        f_stat = float(model.fvalue)
        f_pvalue = float(model.f_pvalue)
        r_squared = float(model.rsquared)

        coefficients = {
            name: float(val) for name, val in zip(coef_names, model.params, strict=False)
        }
        std_errors = {
            name: float(val) for name, val in zip(coef_names, model.bse, strict=False)
        }
        t_stats = {
            name: float(val) for name, val in zip(coef_names, model.tvalues, strict=False)
        }
        t_pvalues = {
            name: float(val) for name, val in zip(coef_names, model.pvalues, strict=False)
        }

        logger.info(
            "MultipleRegression result: F=%.4f, p=%.6f, R2=%.4f, predictors=%d",
            f_stat,
            f_pvalue,
            r_squared,
            n_predictors,
        )

        return TestResult(
            test_name=self.name,
            statistic=f_stat,
            p_value=f_pvalue,
            confidence=p_value_to_confidence(f_pvalue, effect_size=r_squared),
            effect_size=r_squared,
            details={
                "coefficients": coefficients,
                "std_errors": std_errors,
                "t_stats": t_stats,
                "t_pvalues": t_pvalues,
                "r_squared": r_squared,
                "adj_r_squared": float(model.rsquared_adj),
                "n_observations": n,
                "n_predictors": n_predictors,
                "summary": str(model.summary()),
                "factors_used": factor_names,
            },
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """Multiple regression with several predictors requires more data
        than simple OLS.  50 observations is a conservative lower bound to
        maintain reasonable statistical power and avoid overfitting when
        the number of predictors is small (< 5)."""
        return 50
