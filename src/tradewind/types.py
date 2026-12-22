"""Core type definitions for the tradewind signal validation engine.

Every module in tradewind imports from this file. The types form a pipeline:

    TimeSeries -> AlignedPair -> TestResult -> ValidationResult
    -> Signal -> BacktestResult -> AnalysisReport

Design decisions:
- Frozen dataclasses enforce immutability at each pipeline stage, preventing
  accidental mutation of intermediate results. AnalysisReport is the sole
  exception because it is built up incrementally as analyses complete.
- pd.Series fields carry DatetimeIndex metadata that plain lists/arrays lose.
- The Confidence enum collapses continuous p-values into actionable categories
  that downstream consumers (reports, dashboards, trading logic) can branch on
  without reimplementing threshold logic.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Confidence(enum.Enum):
    """Human-readable confidence level derived from statistical evidence.

    Maps the continuous p-value scale to four discrete buckets so that
    downstream consumers (reports, signal generators, risk checks) can make
    decisions without each reimplementing threshold logic.

    Levels:
        HIGH     -- Strong statistical evidence (p < 0.01) with meaningful
                    effect size (|effect| > 0.3).  Safe to act on.
        MODERATE -- Statistically significant (p < 0.05) but either the
                    effect size is small or unknown.  Worth investigating.
        LOW      -- Marginally significant (p < 0.10).  Suggestive but not
                    reliable enough for trading decisions alone.
        NONE     -- No significant evidence (p >= 0.10).  The weather
                    signal does not predict the commodity price.
    """

    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    NONE = "none"


class SignalDirection(enum.Enum):
    """Direction of a trading signal.

    LONG  -- Weather signal predicts price will rise; go long the commodity.
    SHORT -- Weather signal predicts price will fall; go short the commodity.
    FLAT  -- No actionable prediction; stay out of the market.
    """

    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeSeries:
    """The fundamental data unit in tradewind.

    Every data source (weather APIs, price feeds, derived indicators) produces
    TimeSeries instances, and every analysis function consumes them.  Wrapping
    a pd.Series with explicit metadata avoids the common problem of losing
    track of what a series represents after several transformations.

    Attributes:
        name:     Human-readable identifier (e.g. "NOAA Des Moines Precip").
        series:   Values indexed by a pd.DatetimeIndex.  Must be numeric.
        unit:     Physical unit string (e.g. "mm", "USD/bushel", "degC").
                  Empty string when dimensionless.
        source:   Provenance tag (e.g. "NOAA GHCN-D", "CME corn front month").
                  Empty string when unknown.
        metadata: Arbitrary key-value pairs for extra context (station ID,
                  contract code, interpolation method, etc.).
    """

    name: str
    series: pd.Series
    unit: str = ""
    source: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class AlignedPair:
    """Two or more time series aligned to the same date index.

    This is the input to every statistical test.  Alignment is a non-trivial
    step (different sources have different holidays, missing days, and
    frequencies), so we do it once and guarantee these invariants:

    Guarantees:
        - ``weather.series`` and ``price.series`` share the same DatetimeIndex.
        - Neither series contains NaN values.
        - All ``factors`` (if any) share the same index with no NaN values.
        - All series are at the stated ``frequency``.

    Attributes:
        weather:        The weather time series (primary predictor).
        price:          The commodity price time series (response / dependent variable).
        frequency:      Pandas frequency string: 'D' (daily), 'W' (weekly), or
                        'M' (monthly).
        overlap_start:  First date in the shared index.
        overlap_end:    Last date in the shared index.
        n_observations: Number of aligned observations (len of the shared index).
        factors:        Additional variables (other commodity prices, indices,
                        economic data, extra weather variables, etc.). These are
                        available to tests that support multivariate analysis
                        (e.g. multiple regression, partial correlation,
                        conditional Granger causality).
    """

    weather: TimeSeries
    price: TimeSeries
    frequency: str
    overlap_start: date
    overlap_end: date
    n_observations: int
    factors: list[TimeSeries] = field(default_factory=list)


@dataclass(frozen=True)
class TestResult:
    """Output of a single statistical test.

    Each test (Granger causality, transfer entropy, lead-lag correlation, etc.)
    produces one TestResult.  The ``confidence`` field is derived from
    ``p_value`` and ``effect_size`` via :func:`p_value_to_confidence`, so
    consumers never need to re-derive it.

    Attributes:
        test_name:   Identifier for the test (e.g. "granger_causality").
        statistic:   The test's raw statistic value (F-stat, chi-sq, etc.).
        p_value:     Probability of observing the statistic under the null
                     hypothesis (no predictive relationship).
        confidence:  Categorical confidence derived from p_value + effect_size.
        effect_size: Standardized measure of relationship strength (e.g.
                     partial R-squared, Cohen's d).  None when the test does
                     not produce one.
        optimal_lag: The lag (in periods) at which the signal is strongest.
                     None when the test is not lag-aware.
        details:     Arbitrary extra output (residual diagnostics, lag order
                     selection criteria, etc.).
    """

    __test__ = False  # Prevent pytest from trying to collect this as a test class.

    test_name: str
    statistic: float
    p_value: float
    confidence: Confidence
    effect_size: float | None = None
    optimal_lag: int | None = None
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationResult:
    """Output of a validation procedure applied to a TestResult.

    Statistical significance on in-sample data is necessary but not sufficient.
    Validation procedures (walk-forward out-of-sample testing, permutation
    tests, Bonferroni/BH correction) confirm that the signal is robust and not
    an artifact of overfitting or multiple comparisons.

    Attributes:
        method:                Name of the validation method (e.g.
                               "walk_forward", "permutation_test",
                               "bonferroni_correction").
        is_robust:             Whether the original result survives validation.
        original_result:       The in-sample TestResult being validated.
        out_of_sample_results: TestResults from each out-of-sample fold or
                               permutation iteration.
        corrected_p_value:     Multiple-comparison-corrected p-value, if
                               applicable (Bonferroni, BH, etc.).
        permutation_rank:      Rank of the real statistic among permuted
                               statistics, expressed as a fraction in [0, 1].
                               None when the method is not a permutation test.
        details:               Arbitrary extra output (fold boundaries,
                               correction family size, etc.).
    """

    method: str
    is_robust: bool
    original_result: TestResult
    out_of_sample_results: list[TestResult] = field(default_factory=list)
    corrected_p_value: float | None = None
    permutation_rank: float | None = None
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Signal:
    """A trading signal at a point in time.

    Signals are the bridge between statistical evidence and trading.  Each
    signal says: at this timestamp, the weather data suggests going in this
    direction with this strength.

    Attributes:
        timestamp: When the signal is generated (and actionable).
        direction: LONG, SHORT, or FLAT.
        strength:  Confidence-weighted magnitude in [0.0, 1.0].
                   0.0 = no conviction, 1.0 = maximum conviction.
        source:    Which test or ensemble produced this signal.
        metadata:  Arbitrary extra context (contributing indicators,
                   threshold used, etc.).
    """

    timestamp: datetime
    direction: SignalDirection
    strength: float
    source: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BacktestResult:
    """Full output of a historical backtest.

    Given a stream of Signals and historical prices, the backtester produces
    this summary.  All return figures are expressed as decimals (0.15 = 15%).

    Attributes:
        total_return:     Cumulative return over the backtest period.
        sharpe_ratio:     Annualized Sharpe ratio (excess return / volatility).
        max_drawdown:     Largest peak-to-trough decline (as a positive decimal,
                          e.g. 0.20 = 20% drawdown).
        win_rate:         Fraction of trades that were profitable.
        n_trades:         Total number of round-trip trades executed.
        benchmark_return: Buy-and-hold return over the same period, for
                          comparison.
        equity_curve:     Daily portfolio value indexed by date.
        trades:           DataFrame with one row per trade (entry_date,
                          exit_date, direction, pnl, etc.).
        details:          Arbitrary extra output (monthly returns, rolling
                          Sharpe, slippage assumptions, etc.).
    """

    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    n_trades: int
    benchmark_return: float
    equity_curve: pd.Series
    trades: pd.DataFrame
    details: dict = field(default_factory=dict)


@dataclass
class AnalysisReport:
    """The complete output of a tradewind analysis run.

    This is the only *mutable* dataclass because it is built up incrementally:
    statistical tests finish first, then validation, then signal generation,
    then backtesting.  Each stage appends its results rather than requiring
    all results upfront.

    Once fully populated, this object contains everything needed to render a
    report, make a trading decision, or reproduce the analysis.

    Attributes:
        commodity:          Name of the commodity (e.g. "corn", "natural_gas").
        weather_location:   Geographic identifier for the weather data (e.g.
                            "Des Moines, IA", "GHCN:USW00014933").
        weather_variable:   The weather measurement used (e.g. "precipitation",
                            "temperature_max", "soil_moisture").
        date_range:         (start, end) dates of the analysis window.
        n_observations:     Number of aligned observations used.
        test_results:       Results from each statistical test.
        validation_results: Results from each validation procedure.
        signals:            Generated trading signals.
        backtest:           Backtest output, or None if not yet run.
        overall_confidence: Aggregate confidence across all tests and
                            validations.  Defaults to NONE until computed.
        summary:            Human-readable summary of the analysis.
    """

    commodity: str
    weather_location: str
    weather_variable: str
    date_range: tuple[date, date]
    n_observations: int
    test_results: list[TestResult] = field(default_factory=list)
    validation_results: list[ValidationResult] = field(default_factory=list)
    signals: list[Signal] = field(default_factory=list)
    backtest: BacktestResult | None = None
    overall_confidence: Confidence = Confidence.NONE
    summary: str = ""


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def p_value_to_confidence(
    p: float, effect_size: float | None = None
) -> Confidence:
    """Map a p-value and optional effect size to a human-readable confidence level.

    This centralizes threshold logic so that every module in tradewind uses the
    same cutoffs.  The thresholds are intentionally conservative: a HIGH rating
    requires *both* strong statistical significance *and* a meaningful effect
    size, reducing the chance of acting on a statistically significant but
    practically irrelevant signal.

    Thresholds:
        HIGH:     p < 0.01 and (|effect_size| > 0.3 or effect_size is None).
        MODERATE: p < 0.05.
        LOW:      p < 0.10.
        NONE:     p >= 0.10.

    Args:
        p:           The p-value from a statistical test.
        effect_size: Standardized effect size (e.g. partial R-squared,
                     Cohen's d).  When None, the effect-size gate for HIGH
                     is waived -- the caller is asserting the test does not
                     produce an effect size.

    Returns:
        The corresponding :class:`Confidence` level.
    """
    if p < 0.01:
        if effect_size is None or abs(effect_size) > 0.3:
            return Confidence.HIGH
        return Confidence.MODERATE
    if p < 0.05:
        return Confidence.MODERATE
    if p < 0.10:
        return Confidence.LOW
    return Confidence.NONE
