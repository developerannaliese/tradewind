"""Pipeline orchestration.

fetch -> clean -> align -> analyze -> validate -> signal -> backtest -> report.

This is the core engine that ties all tradewind modules together. Both the
library API (validate()) and the CLI call into this.
"""

from __future__ import annotations

import logging

import pandas as pd

from tradewind.analysis import tests as tests_registry
from tradewind.backtest.engine import simulate
from tradewind.config import PipelineConfig, resolve_location, resolve_ticker
from tradewind.data import align, clean_series, ensure_stationary
from tradewind.data import sources as sources_registry
from tradewind.data.dataframe import DataFrameSource
from tradewind.errors import TestError, ValidationError
from tradewind.report import reporters as reporters_registry
from tradewind.signals import generators as generators_registry
from tradewind.types import AnalysisReport, Confidence
from tradewind.validation import validators as validators_registry

logger = logging.getLogger(__name__)


class Pipeline:
    """The main analysis pipeline.

    Coordinates all stages. Each stage is independently testable
    because it operates on the dataclasses defined in types.py.
    """

    def run(
        self,
        commodity: str,
        location: str,
        weather_variable: str = "temperature_2m_mean",
        config: PipelineConfig | None = None,
        factors: list[dict] | None = None,
    ) -> AnalysisReport:
        """Run the full analysis pipeline with built-in data sources.

        Parameters
        ----------
        commodity:
            Human-readable commodity name (e.g. ``"corn"``, ``"coffee"``)
            or a known alias.  Resolved to a ticker via
            :func:`~tradewind.config.resolve_ticker`.
        location:
            Human-readable location name (e.g. ``"Chicago, USA"``).
            Resolved to coordinates via
            :func:`~tradewind.config.resolve_location`.
        weather_variable:
            Open-Meteo variable name (default ``"temperature_2m_mean"``).
        config:
            Pipeline configuration.  ``None`` uses defaults.
        factors:
            Optional list of additional factor variables to include in
            the analysis.  Each dict must contain ``"source"`` (a
            registered source name such as ``"yahoo"`` or ``"openmeteo"``)
            and ``"identifier"`` (the ticker, location, etc.).  For
            weather-type sources an optional ``"weather_variable"`` key
            may be included (e.g.
            ``{"source": "openmeteo", "identifier": "São Paulo",
            "weather_variable": "precipitation_sum"}``).

        Returns
        -------
        AnalysisReport
            The completed analysis report.

        Raises
        ------
        DataError
            If fetching or aligning data fails irrecoverably.
        """
        if config is None:
            config = PipelineConfig()

        logger.info(
            "Starting pipeline: commodity=%r, location=%r, variable=%r",
            commodity,
            location,
            weather_variable,
        )

        # -- Resolve human-readable names to API identifiers ----------------
        ticker = resolve_ticker(commodity)
        coords = resolve_location(location)
        logger.info(
            "Resolved %r -> ticker %r, %r -> coords %s",
            commodity, ticker, location, coords,
        )

        # -- 1. Fetch weather -----------------------------------------------
        weather_source = sources_registry.get(config.weather_source)
        logger.info("Fetching weather from %r", config.weather_source)
        weather_ts = weather_source.fetch(
            location,
            start_date=config.start_date,
            end_date=config.end_date,
            weather_variable=weather_variable,
        )

        # -- 2. Fetch prices ------------------------------------------------
        price_source = sources_registry.get(config.price_source)
        logger.info("Fetching prices from %r for ticker %r", config.price_source, ticker)
        price_ts = price_source.fetch(
            commodity,
            start_date=config.start_date,
            end_date=config.end_date,
        )

        # -- 3. Clean -------------------------------------------------------
        # TimeSeries is a frozen dataclass -- rebuild with cleaned series.
        from tradewind.types import TimeSeries

        logger.info("Cleaning raw series")
        weather_cleaned = TimeSeries(
            name=weather_ts.name,
            series=clean_series(weather_ts.series),
            unit=weather_ts.unit,
            source=weather_ts.source,
            metadata=weather_ts.metadata,
        )
        price_cleaned = TimeSeries(
            name=price_ts.name,
            series=clean_series(price_ts.series),
            unit=price_ts.unit,
            source=price_ts.source,
            metadata=price_ts.metadata,
        )

        # -- 3a. Stationarity check -----------------------------------------
        # Auto-difference non-stationary series so that tests assuming
        # stationarity (Granger causality, transfer entropy) are valid.
        w_stat, w_diffs = ensure_stationary(weather_cleaned.series)
        p_stat, p_diffs = ensure_stationary(price_cleaned.series)
        if w_diffs > 0:
            weather_cleaned = TimeSeries(
                name=weather_cleaned.name,
                series=w_stat,
                unit=weather_cleaned.unit,
                source=weather_cleaned.source,
                metadata={
                    **weather_cleaned.metadata,
                    "differenced": w_diffs,
                },
            )
        if p_diffs > 0:
            price_cleaned = TimeSeries(
                name=price_cleaned.name,
                series=p_stat,
                unit=price_cleaned.unit,
                source=price_cleaned.source,
                metadata={
                    **price_cleaned.metadata,
                    "differenced": p_diffs,
                },
            )

        # -- 3b. Fetch, clean, and collect additional factors -----------------
        factor_series: list[TimeSeries] = []
        if factors:
            for i, factor_spec in enumerate(factors):
                f_source_name = factor_spec["source"]
                f_identifier = factor_spec["identifier"]
                f_kwargs: dict = {}
                if "weather_variable" in factor_spec:
                    f_kwargs["weather_variable"] = factor_spec["weather_variable"]

                logger.info(
                    "Fetching factor %d/%d from %r: %r",
                    i + 1, len(factors), f_source_name, f_identifier,
                )
                f_source = sources_registry.get(f_source_name)
                f_ts = f_source.fetch(
                    f_identifier,
                    start_date=config.start_date,
                    end_date=config.end_date,
                    **f_kwargs,
                )
                f_cleaned = TimeSeries(
                    name=f_ts.name,
                    series=clean_series(f_ts.series),
                    unit=f_ts.unit,
                    source=f_ts.source,
                    metadata=f_ts.metadata,
                )
                factor_series.append(f_cleaned)

        # -- 4. Align -------------------------------------------------------
        logger.info("Aligning weather and price series at frequency %r", config.frequency)
        pair = align(
            weather_cleaned,
            price_cleaned,
            frequency=config.frequency,
            factors=factor_series or None,
        )

        # -- 5. Build report shell ------------------------------------------
        report = AnalysisReport(
            commodity=commodity,
            weather_location=location,
            weather_variable=weather_variable,
            date_range=(pair.overlap_start, pair.overlap_end),
            n_observations=pair.n_observations,
        )

        # -- 6-13. Run remaining stages ------------------------------------
        self._run_stages(pair, config, report)

        return report

    def run_from_dataframes(
        self,
        weather_df: pd.DataFrame,
        price_df: pd.DataFrame,
        weather_column: str,
        price_column: str,
        config: PipelineConfig | None = None,
        factor_dfs: list[tuple[pd.DataFrame, str]] | None = None,
    ) -> AnalysisReport:
        """Run the pipeline with user-supplied DataFrames.

        Parameters
        ----------
        weather_df:
            DataFrame with a DatetimeIndex containing weather observations.
        price_df:
            DataFrame with a DatetimeIndex containing price data.
        weather_column:
            Column name in *weather_df* to use as the weather series.
        price_column:
            Column name in *price_df* to use as the price series.
        config:
            Pipeline configuration.  ``None`` uses defaults.
        factor_dfs:
            Optional list of ``(DataFrame, column_name)`` tuples for
            additional factor variables.  Each DataFrame must have a
            DatetimeIndex.

        Returns
        -------
        AnalysisReport
            The completed analysis report.

        Raises
        ------
        DataError
            If the DataFrames are invalid or alignment fails.
        """
        if config is None:
            config = PipelineConfig()

        logger.info(
            "Starting pipeline from DataFrames: weather_col=%r, price_col=%r",
            weather_column,
            price_column,
        )

        # -- Fetch from DataFrameSource adapters ----------------------------
        weather_source = DataFrameSource(weather_df, name="user_weather")
        price_source = DataFrameSource(price_df, name="user_price")

        weather_ts = weather_source.fetch(
            weather_column,
            start_date=config.start_date,
            end_date=config.end_date,
        )
        price_ts = price_source.fetch(
            price_column,
            start_date=config.start_date,
            end_date=config.end_date,
        )

        # -- Clean ----------------------------------------------------------
        from tradewind.types import TimeSeries

        logger.info("Cleaning raw series")
        weather_cleaned = TimeSeries(
            name=weather_ts.name,
            series=clean_series(weather_ts.series),
            unit=weather_ts.unit,
            source=weather_ts.source,
            metadata=weather_ts.metadata,
        )
        price_cleaned = TimeSeries(
            name=price_ts.name,
            series=clean_series(price_ts.series),
            unit=price_ts.unit,
            source=price_ts.source,
            metadata=price_ts.metadata,
        )

        # -- Stationarity check ----------------------------------------------
        w_stat, w_diffs = ensure_stationary(weather_cleaned.series)
        p_stat, p_diffs = ensure_stationary(price_cleaned.series)
        if w_diffs > 0:
            weather_cleaned = TimeSeries(
                name=weather_cleaned.name,
                series=w_stat,
                unit=weather_cleaned.unit,
                source=weather_cleaned.source,
                metadata={
                    **weather_cleaned.metadata,
                    "differenced": w_diffs,
                },
            )
        if p_diffs > 0:
            price_cleaned = TimeSeries(
                name=price_cleaned.name,
                series=p_stat,
                unit=price_cleaned.unit,
                source=price_cleaned.source,
                metadata={
                    **price_cleaned.metadata,
                    "differenced": p_diffs,
                },
            )

        # -- Fetch, clean, and collect additional factors ---------------------
        factor_series: list[TimeSeries] = []
        if factor_dfs:
            for i, (f_df, f_col) in enumerate(factor_dfs):
                logger.info(
                    "Processing factor DataFrame %d/%d: column %r",
                    i + 1, len(factor_dfs), f_col,
                )
                f_source = DataFrameSource(f_df, name=f"user_factor_{i}")
                f_ts = f_source.fetch(
                    f_col,
                    start_date=config.start_date,
                    end_date=config.end_date,
                )
                f_cleaned = TimeSeries(
                    name=f_ts.name,
                    series=clean_series(f_ts.series),
                    unit=f_ts.unit,
                    source=f_ts.source,
                    metadata=f_ts.metadata,
                )
                factor_series.append(f_cleaned)

        # -- Align ----------------------------------------------------------
        logger.info("Aligning weather and price series at frequency %r", config.frequency)
        pair = align(
            weather_cleaned,
            price_cleaned,
            frequency=config.frequency,
            factors=factor_series or None,
        )

        # -- Build report shell ---------------------------------------------
        report = AnalysisReport(
            commodity=price_column,
            weather_location="user-supplied",
            weather_variable=weather_column,
            date_range=(pair.overlap_start, pair.overlap_end),
            n_observations=pair.n_observations,
        )

        # -- Run remaining stages -------------------------------------------
        self._run_stages(pair, config, report)

        return report

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_stages(
        self,
        pair,
        config: PipelineConfig,
        report: AnalysisReport,
    ) -> None:
        """Run analyze -> validate -> signal -> backtest -> report stages.

        Mutates *report* in place, appending results from each stage.
        """

        # -- 6. Analyze -----------------------------------------------------
        self._run_tests(pair, config, report)

        # -- 7. Validate ----------------------------------------------------
        self._run_validators(pair, config, report)

        # -- 8. Signal generation -------------------------------------------
        self._run_signal_generators(pair, config, report)

        # -- 9. Backtest ----------------------------------------------------
        if config.run_backtest and report.signals:
            self._run_backtest(pair, report)

        # -- 10. Compute overall confidence ---------------------------------
        self._compute_overall_confidence(report)

        # -- 11. Generate summary -------------------------------------------
        report.summary = self._generate_summary(report)
        logger.info("Summary: %s", report.summary)

        # -- 12. Report -----------------------------------------------------
        self._run_reporters(config, report)

    def _run_tests(
        self,
        pair,
        config: PipelineConfig,
        report: AnalysisReport,
    ) -> None:
        """Run all configured statistical tests."""
        if config.tests is not None:
            test_names = config.tests
        else:
            test_names = list(tests_registry.list_all().keys())

        logger.info("Running %d statistical test(s): %s", len(test_names), test_names)

        for name in test_names:
            try:
                test = tests_registry.get(name)
                result = test.run(pair, max_lag=config.max_lag)
                report.test_results.append(result)
                logger.info(
                    "Test %r: statistic=%.4f, p=%.4f, confidence=%s",
                    name,
                    result.statistic,
                    result.p_value,
                    result.confidence.value,
                )
            except TestError as exc:
                logger.warning("Test %r failed, skipping: %s", name, exc)
            except KeyError:
                logger.warning("Test %r not found in registry, skipping", name)

    def _run_validators(
        self,
        pair,
        config: PipelineConfig,
        report: AnalysisReport,
    ) -> None:
        """Run all configured validators against each test result."""
        if config.validators is not None:
            validator_names = config.validators
        else:
            validator_names = list(validators_registry.list_all().keys())

        if not report.test_results:
            logger.info("No test results to validate, skipping validation")
            return

        logger.info(
            "Running %d validator(s) across %d test result(s)",
            len(validator_names),
            len(report.test_results),
        )

        for v_name in validator_names:
            try:
                validator = validators_registry.get(v_name)
            except KeyError:
                logger.warning("Validator %r not found in registry, skipping", v_name)
                continue

            for test_result in report.test_results:
                # Look up the test object by matching its .name property,
                # since registry keys may differ from the test's own name.
                test_obj = None
                for _key, t in tests_registry.list_all().items():
                    if t.name == test_result.test_name:
                        test_obj = t
                        break
                if test_obj is None:
                    # Fallback: try the registry key directly.
                    try:
                        test_obj = tests_registry.get(test_result.test_name)
                    except KeyError:
                        pass

                if test_obj is None:
                    logger.warning(
                        "Could not find test object for %r, skipping validation",
                        test_result.test_name,
                    )
                    continue

                try:
                    vr = validator.validate(
                        pair,
                        test_obj,
                        test_result,
                        n_permutations=config.n_permutations,
                        n_windows=config.walk_forward_windows,
                        significance_level=config.significance_level,
                        results=report.test_results,
                    )
                    report.validation_results.append(vr)
                    logger.info(
                        "Validator %r on test %r: robust=%s",
                        v_name,
                        test_result.test_name,
                        vr.is_robust,
                    )
                except ValidationError as exc:
                    logger.warning(
                        "Validator %r failed on test %r, skipping: %s",
                        v_name,
                        test_result.test_name,
                        exc,
                    )

    def _run_signal_generators(
        self,
        pair,
        config: PipelineConfig,
        report: AnalysisReport,
    ) -> None:
        """Run all configured signal generators."""
        if config.signal_generators is not None:
            gen_names = config.signal_generators
        else:
            gen_names = list(generators_registry.list_all().keys())

        logger.info("Running %d signal generator(s): %s", len(gen_names), gen_names)

        for name in gen_names:
            try:
                generator = generators_registry.get(name)
                signals = generator.generate(pair, report.test_results)
                report.signals.extend(signals)
                logger.info("Generator %r produced %d signal(s)", name, len(signals))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Signal generator %r failed, skipping: %s", name, exc)

    def _run_backtest(
        self,
        pair,
        report: AnalysisReport,
    ) -> None:
        """Run the backtest engine."""
        logger.info("Running backtest with %d signal(s)", len(report.signals))
        try:
            report.backtest = simulate(pair, report.signals)
            logger.info(
                "Backtest: total_return=%.4f, sharpe=%.2f, max_dd=%.4f",
                report.backtest.total_return,
                report.backtest.sharpe_ratio,
                report.backtest.max_drawdown,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Backtest failed: %s", exc)

    @staticmethod
    def _compute_overall_confidence(report: AnalysisReport) -> None:
        """Compute the aggregate confidence across all tests and validations.

        If any validation is robust AND any test has HIGH or MODERATE
        confidence, set overall to the best test confidence. Otherwise NONE.
        """
        any_robust = any(vr.is_robust for vr in report.validation_results)

        # Find the best test confidence (HIGH > MODERATE > LOW > NONE).
        confidence_rank = {
            Confidence.HIGH: 3,
            Confidence.MODERATE: 2,
            Confidence.LOW: 1,
            Confidence.NONE: 0,
        }

        best_confidence = Confidence.NONE
        for tr in report.test_results:
            if confidence_rank[tr.confidence] > confidence_rank[best_confidence]:
                best_confidence = tr.confidence

        if any_robust and best_confidence in (Confidence.HIGH, Confidence.MODERATE):
            report.overall_confidence = best_confidence
        else:
            report.overall_confidence = Confidence.NONE

        logger.info(
            "Overall confidence: %s (any_robust=%s, best_test=%s)",
            report.overall_confidence.value,
            any_robust,
            best_confidence.value,
        )

    @staticmethod
    def _generate_summary(report: AnalysisReport) -> str:
        """Generate a one-line natural language summary of the analysis."""
        confidence = report.overall_confidence

        if confidence is Confidence.HIGH:
            strength = "strong"
        elif confidence is Confidence.MODERATE:
            strength = "moderate"
        elif confidence is Confidence.LOW:
            strength = "weak"
        else:
            strength = "no significant"

        n_robust = sum(1 for vr in report.validation_results if vr.is_robust)
        n_valid = len(report.validation_results)

        summary = (
            f"{strength.capitalize()} weather-price signal detected between "
            f"{report.weather_variable} at {report.weather_location} and "
            f"{report.commodity} over {report.n_observations} observations "
            f"({report.date_range[0]} to {report.date_range[1]})"
        )

        if n_valid > 0:
            summary += f"; {n_robust}/{n_valid} validation(s) robust"

        if report.backtest is not None:
            summary += (
                f"; backtest return {report.backtest.total_return:+.1%} "
                f"vs benchmark {report.backtest.benchmark_return:+.1%}"
            )

        summary += "."
        return summary

    @staticmethod
    def _run_reporters(config: PipelineConfig, report: AnalysisReport) -> None:
        """Invoke all configured reporters."""
        for name in config.reporters:
            try:
                reporter = reporters_registry.get(name)
                reporter.render(report)
                logger.info("Reporter %r finished", name)
            except KeyError:
                logger.warning("Reporter %r not found in registry, skipping", name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Reporter %r failed: %s", name, exc)
