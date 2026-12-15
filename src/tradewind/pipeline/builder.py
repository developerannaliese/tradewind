"""Fluent builder for constructing custom tradewind pipelines.

Usage:
    report = (
        PipelineBuilder()
        .with_weather("openmeteo", "São Paulo", "precipitation_sum")
        .with_prices("yahoo", "KC=F")
        .add_test("pearson")
        .add_test("granger")
        .add_validator("monte_carlo", n_permutations=5000)
        .skip_backtest()
        .format("json")
        .run()
    )
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from tradewind.config import PipelineConfig
from tradewind.pipeline.runner import Pipeline
from tradewind.types import AnalysisReport

logger = logging.getLogger(__name__)


class PipelineBuilder:
    """Fluent builder that constructs a :class:`PipelineConfig` incrementally.

    Every setter method returns ``self`` so calls can be chained.  When
    :meth:`run` is called the builder freezes the configuration into a
    :class:`PipelineConfig` and delegates to :class:`Pipeline`.

    Two modes are supported:

    1. **API mode** -- set weather/price source names and identifiers via
       :meth:`with_weather` / :meth:`with_prices`.  The pipeline fetches
       data from the registered sources at run time.
    2. **DataFrame mode** -- supply raw DataFrames via
       :meth:`with_weather_dataframe` / :meth:`with_price_dataframe`.
       The pipeline wraps them in :class:`DataFrameSource` adapters.

    Mixing the two modes within the same builder is not supported; calling
    a DataFrame setter after an API setter (or vice-versa) replaces the
    previous choice.
    """

    def __init__(self) -> None:
        # -- API-mode settings -----------------------------------------------
        self._weather_source: str = "openmeteo"
        self._weather_identifier: str | None = None
        self._weather_variable: str = "temperature_2m_mean"
        self._price_source: str = "yahoo"
        self._price_identifier: str | None = None

        # -- DataFrame-mode settings -----------------------------------------
        self._weather_df: pd.DataFrame | None = None
        self._weather_column: str | None = None
        self._price_df: pd.DataFrame | None = None
        self._price_column: str | None = None

        # -- Factor settings (API and DataFrame modes) -------------------------
        self._factors: list[dict] = []
        self._factor_dfs: list[tuple[pd.DataFrame, str]] = []

        # -- Shared pipeline settings ----------------------------------------
        self._tests: list[str] = []
        self._validators: list[str] = []
        self._validator_kwargs: dict[str, dict] = {}
        self._signal_generators: list[str] = []
        self._run_backtest: bool = True
        self._reporters: list[str] = ["terminal"]
        self._start_date: date | None = None
        self._end_date: date | None = None
        self._frequency: str = "D"
        self._max_lag: int = 30
        self._n_permutations: int = 10_000
        self._walk_forward_windows: int = 5
        self._significance_level: float = 0.05

    # ------------------------------------------------------------------
    # API-mode data setters
    # ------------------------------------------------------------------

    def with_weather(
        self,
        source: str,
        identifier: str,
        variable: str = "temperature_2m_mean",
    ) -> PipelineBuilder:
        """Set the weather data source, location identifier, and variable.

        Parameters
        ----------
        source:
            Registered source name (e.g. ``"openmeteo"``).
        identifier:
            Location identifier passed to the source's ``fetch()`` method
            (e.g. ``"São Paulo, Brazil"``).
        variable:
            Weather variable name (default ``"temperature_2m_mean"``).
        """
        self._weather_source = source
        self._weather_identifier = identifier
        self._weather_variable = variable
        # Clear DataFrame mode if it was set.
        self._weather_df = None
        self._weather_column = None
        return self

    def with_prices(self, source: str, identifier: str) -> PipelineBuilder:
        """Set the price data source and commodity identifier.

        Parameters
        ----------
        source:
            Registered source name (e.g. ``"yahoo"``).
        identifier:
            Commodity name or ticker passed to the source's ``fetch()``
            method (e.g. ``"corn"``, ``"KC=F"``).
        """
        self._price_source = source
        self._price_identifier = identifier
        # Clear DataFrame mode if it was set.
        self._price_df = None
        self._price_column = None
        return self

    # ------------------------------------------------------------------
    # DataFrame-mode data setters
    # ------------------------------------------------------------------

    def with_weather_dataframe(
        self,
        df: pd.DataFrame,
        column: str,
    ) -> PipelineBuilder:
        """Use a user-supplied DataFrame for weather data.

        Parameters
        ----------
        df:
            DataFrame with a DatetimeIndex containing weather observations.
        column:
            Column name within *df* to use as the weather series.
        """
        self._weather_df = df
        self._weather_column = column
        # Clear API mode if it was set.
        self._weather_identifier = None
        return self

    def with_price_dataframe(
        self,
        df: pd.DataFrame,
        column: str,
    ) -> PipelineBuilder:
        """Use a user-supplied DataFrame for price data.

        Parameters
        ----------
        df:
            DataFrame with a DatetimeIndex containing price data.
        column:
            Column name within *df* to use as the price series.
        """
        self._price_df = df
        self._price_column = column
        # Clear API mode if it was set.
        self._price_identifier = None
        return self

    # ------------------------------------------------------------------
    # Additional factors
    # ------------------------------------------------------------------

    def add_factor(self, source: str, identifier: str, **kwargs: object) -> PipelineBuilder:
        """Add an additional factor variable (another price, index, weather var, etc.).

        Parameters
        ----------
        source:
            Registered source name (e.g. ``"yahoo"``, ``"openmeteo"``).
        identifier:
            Identifier passed to the source's ``fetch()`` method (e.g.
            ``"crude-oil"`` for a price source, ``"São Paulo"`` for a
            weather source).
        **kwargs:
            Extra keyword arguments forwarded to the factor fetch (e.g.
            ``weather_variable="precipitation_sum"`` for an Open-Meteo
            source).
        """
        spec: dict = {"source": source, "identifier": identifier}
        spec.update(kwargs)
        self._factors.append(spec)
        return self

    def add_factor_dataframe(self, df: pd.DataFrame, column: str) -> PipelineBuilder:
        """Add an additional factor variable from a user-supplied DataFrame.

        Parameters
        ----------
        df:
            DataFrame with a DatetimeIndex containing the factor data.
        column:
            Column name within *df* to use as the factor series.
        """
        self._factor_dfs.append((df, column))
        return self

    # ------------------------------------------------------------------
    # Analysis configuration
    # ------------------------------------------------------------------

    def add_test(self, name: str) -> PipelineBuilder:
        """Add a statistical test to the pipeline.

        Parameters
        ----------
        name:
            Registered test name (e.g. ``"pearson"``, ``"granger"``).
        """
        if name not in self._tests:
            self._tests.append(name)
        return self

    def add_validator(self, name: str, **kwargs: object) -> PipelineBuilder:
        """Add a validation procedure to the pipeline.

        Parameters
        ----------
        name:
            Registered validator name (e.g. ``"monte_carlo"``,
            ``"walk_forward"``).
        **kwargs:
            Extra keyword arguments forwarded to the validator (e.g.
            ``n_permutations=5000``).  These override the top-level
            pipeline settings for *this specific validator*.
        """
        if name not in self._validators:
            self._validators.append(name)
        if kwargs:
            self._validator_kwargs[name] = dict(kwargs)
        return self

    def add_signal_generator(self, name: str) -> PipelineBuilder:
        """Add a signal generator to the pipeline.

        Parameters
        ----------
        name:
            Registered generator name (e.g. ``"zscore"``, ``"hmm"``,
            ``"ensemble"``).
        """
        if name not in self._signal_generators:
            self._signal_generators.append(name)
        return self

    def skip_backtest(self) -> PipelineBuilder:
        """Disable the backtest stage."""
        self._run_backtest = False
        return self

    def format(self, reporter_name: str) -> PipelineBuilder:
        """Set the output reporter.

        Replaces the default reporter list with the given reporter.

        Parameters
        ----------
        reporter_name:
            Registered reporter name (e.g. ``"terminal"``, ``"json"``,
            ``"csv"``, ``"chart"``).
        """
        self._reporters = [reporter_name]
        return self

    # ------------------------------------------------------------------
    # Pipeline tuning
    # ------------------------------------------------------------------

    def date_range(self, start: date, end: date) -> PipelineBuilder:
        """Set the analysis date window.

        Parameters
        ----------
        start:
            Inclusive start date.
        end:
            Inclusive end date.
        """
        self._start_date = start
        self._end_date = end
        return self

    def frequency(self, freq: str) -> PipelineBuilder:
        """Set the resampling frequency.

        Parameters
        ----------
        freq:
            Pandas frequency string -- ``"D"`` (daily), ``"W"`` (weekly),
            or ``"M"`` (monthly).
        """
        self._frequency = freq
        return self

    def max_lag(self, lag: int) -> PipelineBuilder:
        """Set the maximum number of lag periods to test.

        Parameters
        ----------
        lag:
            Maximum lag in periods.
        """
        self._max_lag = lag
        return self

    def permutations(self, n: int) -> PipelineBuilder:
        """Set the number of permutations for Monte Carlo validation.

        Parameters
        ----------
        n:
            Number of permutation iterations.
        """
        self._n_permutations = n
        return self

    # ------------------------------------------------------------------
    # Build & run
    # ------------------------------------------------------------------

    def _build_config(self) -> PipelineConfig:
        """Freeze the accumulated settings into a PipelineConfig."""
        return PipelineConfig(
            weather_source=self._weather_source,
            price_source=self._price_source,
            tests=self._tests or None,
            validators=self._validators or None,
            signal_generators=self._signal_generators or None,
            run_backtest=self._run_backtest,
            reporters=self._reporters,
            start_date=self._start_date,
            end_date=self._end_date,
            frequency=self._frequency,
            max_lag=self._max_lag,
            n_permutations=self._n_permutations,
            walk_forward_windows=self._walk_forward_windows,
            significance_level=self._significance_level,
        )

    def run(self) -> AnalysisReport:
        """Build the configuration and execute the pipeline.

        Automatically chooses between :meth:`Pipeline.run` (API sources) and
        :meth:`Pipeline.run_from_dataframes` (user-supplied DataFrames)
        based on which setters were called.

        Returns
        -------
        AnalysisReport
            The completed analysis report.

        Raises
        ------
        ValueError
            If required data sources have not been configured.
        """
        config = self._build_config()
        pipeline = Pipeline()

        use_weather_df = self._weather_df is not None and self._weather_column is not None
        use_price_df = self._price_df is not None and self._price_column is not None

        # -- Full DataFrame mode --------------------------------------------
        if use_weather_df and use_price_df:
            logger.info("Running pipeline in DataFrame mode")
            return pipeline.run_from_dataframes(
                weather_df=self._weather_df,  # type: ignore[arg-type]
                price_df=self._price_df,  # type: ignore[arg-type]
                weather_column=self._weather_column,  # type: ignore[arg-type]
                price_column=self._price_column,  # type: ignore[arg-type]
                config=config,
                factor_dfs=self._factor_dfs or None,
            )

        # -- Full API mode --------------------------------------------------
        if self._weather_identifier is not None and self._price_identifier is not None:
            logger.info("Running pipeline in API mode")
            return pipeline.run(
                commodity=self._price_identifier,
                location=self._weather_identifier,
                weather_variable=self._weather_variable,
                config=config,
                factors=self._factors or None,
            )

        # -- Mixed mode: one DF, one API source -----------------------------
        # This requires fetching the API-sourced data manually, then using
        # run_from_dataframes for the shared clean/align/analyze path.
        # For simplicity, we support the two pure modes and raise for mixed.
        if use_weather_df or use_price_df:
            raise ValueError(
                "Mixed mode (one DataFrame + one API source) is not yet "
                "supported.  Use either with_weather/with_prices for both, "
                "or with_weather_dataframe/with_price_dataframe for both."
            )

        raise ValueError(
            "Incomplete pipeline configuration.  "
            "Call with_weather()/with_prices() or "
            "with_weather_dataframe()/with_price_dataframe() before run()."
        )
