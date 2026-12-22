# tradewind

Validate whether weather signals predict commodity prices.

## What it does

You give it a commodity and a location. It pulls historical weather data
(Open-Meteo) and price data (Yahoo Finance), runs 10 statistical tests to
measure the relationship, validates the results with walk-forward testing
and Monte Carlo permutations, generates trading signals, and backtests
them against a buy-and-hold benchmark. It tells you if the signal is real
or noise -- confidence-scored and bullshit-tested.

## Quick start

```
pip install tradewind
```

Python:

```python
from tradewind import validate

report = validate("coffee", "São Paulo")
print(report.summary)
print(report.overall_confidence)  # Confidence.HIGH / MODERATE / LOW / NONE
```

CLI:

```bash
tradewind analyze coffee "São Paulo"
```

## Sample output

```
╭──────────── Tradewind Analysis ────────────╮
│ Commodity:        cocoa                     │
│ Location:         Abidjan, Ivory Coast      │
│ Weather Variable: soil_moisture_0_to_7cm    │
│ Date Range:       2019-01-01 to 2024-12-15  │
│ Observations:     2,170                     │
╰─────────────────────────────────────────────╯

              Statistical Tests
┌────────────────────┬──────────┬────────┬────────────┬─────┐
│ Test               │ Statistic│ p-value│ Confidence │ Lag │
├────────────────────┼──────────┼────────┼────────────┼─────┤
│ pearson            │  -0.3812 │ 0.0000 │ HIGH       │  -- │
│ spearman           │  -0.3647 │ 0.0000 │ HIGH       │  -- │
│ lagged_xcorr       │  -0.4253 │ 0.0003 │ HIGH       │  12 │
│ granger_causality  │   4.1820 │ 0.0210 │ MODERATE   │   8 │
│ mutual_information │   0.0891 │ 0.0010 │ MODERATE   │  -- │
│ transfer_entropy   │   0.0234 │ 0.0040 │ MODERATE   │   1 │
│ linear_regression  │  48.2100 │ 0.0000 │ HIGH       │  -- │
│ spectral           │   0.4710 │ 0.0012 │ HIGH       │  -- │
└────────────────────┴──────────┴────────┴────────────┴─────┘

           Validation Results
┌──────────────────────┬─────────┬──────────────────┐
│ Method               │ Robust? │ Corrected p-value│
├──────────────────────┼─────────┼──────────────────┤
│ walk_forward         │ ✔       │ 0.0031           │
│ monte_carlo          │ ✔       │ 0.0080           │
│ multiple_testing     │ ✔       │ 0.0001           │
│ signal_decay         │ ✔       │ 0.3200           │
└──────────────────────┴─────────┴──────────────────┘

╭────────── Signal Summary ──────────╮
│ Total Signals: 187                 │
│   94 long  |  93 short  |  0 flat  │
╰────────────────────────────────────╯

         Backtest Performance
┌──────────────┬─────────┬───────────┐
│ Metric       │   Value │ Benchmark │
├──────────────┼─────────┼───────────┤
│ Total Return │ +3.3400 │    0.8120 │
│ Sharpe Ratio │  0.8500 │        -- │
│ Max Drawdown │  0.1820 │        -- │
│ Win Rate     │  0.5400 │        -- │
│ N Trades     │      74 │        -- │
└──────────────┴─────────┴───────────┘

╭──────────────────── Verdict ────────────────────╮
│ Overall Confidence: HIGH                        │
│                                                 │
│ Strong weather-price signal detected between    │
│ soil_moisture_0_to_7cm at Abidjan, Ivory Coast  │
│ and cocoa over 2,170 observations (2019-01-01   │
│ to 2024-12-15); 4/4 validation(s) robust;       │
│ backtest return +334.0% vs benchmark +81.2%.    │
╰─────────────────────────────────────────────────╯
```

## CLI usage

The CLI is built on Click and exposes one analysis command plus four
discovery commands.

### Analyze

```bash
# Basic analysis -- temperature vs coffee price
tradewind analyze coffee "São Paulo"

# Specify a different weather variable and lag window
tradewind analyze wheat "Kansas City" --weather-var precipitation_sum --lag 60

# JSON output with chart export
tradewind analyze natural-gas "Chicago" --format json --chart output.png

# Custom date range and permutation count
tradewind analyze corn "Des Moines" --start 2015-01-01 --end 2023-12-31 --permutations 50000

# Skip the backtest stage
tradewind analyze soybeans "Buenos Aires" --no-backtest
```

### Discovery

```bash
tradewind list-tests        # All registered statistical tests
tradewind list-sources      # All registered data sources
tradewind list-validators   # All registered validation methods
tradewind list-signals      # All registered signal generators
```

### Options reference

| Option            | Default                | Description                             |
|-------------------|------------------------|-----------------------------------------|
| `--weather-var`   | `temperature_2m_mean`  | Open-Meteo weather variable to test     |
| `--start`         | Earliest available     | Start date (YYYY-MM-DD)                 |
| `--end`           | Today                  | End date (YYYY-MM-DD)                   |
| `--lag`           | `30`                   | Maximum lag in days to test             |
| `--permutations`  | `10000`                | Number of Monte Carlo permutations      |
| `--format`        | `terminal`             | Output format: `terminal`, `json`, `csv`|
| `--chart`         | None                   | Export chart to file path               |
| `--no-backtest`   | Off                    | Skip the backtest stage                 |

## Library API

### One-call validation

```python
from tradewind import validate

report = validate("coffee", "São Paulo")
report = validate("wheat", "Kansas City", weather_variable="precipitation_sum")
```

`validate()` returns an `AnalysisReport` with test results, validation
results, signals, backtest metrics, and an overall confidence score.

### Pipeline (direct)

```python
from tradewind import Pipeline, PipelineConfig

config = PipelineConfig(
    max_lag=60,
    n_permutations=20_000,
    significance_level=0.01,
    run_backtest=True,
)
report = Pipeline().run("corn", "Chicago", config=config)
```

### PipelineBuilder (fluent)

```python
from tradewind import PipelineBuilder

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
```

### BYO data (`run_from_dataframes`)

If you have your own weather or price data, skip the built-in sources
entirely:

```python
import pandas as pd
from tradewind import Pipeline

weather_df = pd.read_csv("my_weather.csv", parse_dates=["date"], index_col="date")
price_df = pd.read_csv("my_prices.csv", parse_dates=["date"], index_col="date")

report = Pipeline().run_from_dataframes(
    weather_df=weather_df,
    price_df=price_df,
    weather_column="temperature",
    price_column="close",
)
```

Or use the builder:

```python
from tradewind import PipelineBuilder

report = (
    PipelineBuilder()
    .with_weather_dataframe(weather_df, "temperature")
    .with_price_dataframe(price_df, "close")
    .add_test("pearson")
    .add_test("lagged_xcorr")
    .run()
)
```

## Statistical tests

tradewind runs 10 tests covering correlation, causality, regression,
information theory, and frequency-domain analysis.

| Test | What it measures | When to use it |
|------|-----------------|----------------|
| **Pearson correlation** | Linear relationship strength (r) | First check for any weather-price link |
| **Spearman correlation** | Monotonic relationship strength (rank-based) | Non-linear or outlier-heavy data |
| **Lagged cross-correlation** | Optimal delay between weather and price movements | Finding how many days weather leads price |
| **Granger causality** | Whether past weather improves price forecasts (F-test) | Testing predictive precedence with linear models |
| **Mutual information** | Total statistical dependence (linear + non-linear) | Detecting any form of relationship, including thresholds |
| **Transfer entropy** | Directed non-linear information flow over time | Non-linear version of Granger -- captures threshold effects |
| **Linear regression** | Price change per unit weather change (slope, R-squared) | Quantifying the magnitude and direction of the effect |
| **Multiple regression** | Combined explanatory power of several weather variables | Modeling temperature + rainfall + humidity jointly |
| **Spectral analysis** | Shared cyclical patterns at specific frequencies | Seasonal relationships (annual, quarterly) |
| **Wavelet decomposition** | Timescale at which the relationship is strongest | Daily noise vs weekly trends vs monthly cycles |

## Validation methods

Statistical significance on historical data is not enough. These four
validators check whether the signal is real and durable.

| Validator | What it proves |
|-----------|---------------|
| **Walk-forward** | Signal persists across multiple non-overlapping time periods (not overfit to one era) |
| **Monte Carlo permutation** | Signal is stronger than what random chance produces (block-permutation preserving autocorrelation) |
| **Multiple testing correction** | Signal survives Bonferroni and Benjamini-Hochberg FDR correction (not a false discovery from testing many pairs) |
| **Signal decay detection** | Signal has not weakened over time (the edge has not been arbitraged away) |

## Signal generators

| Generator | Description |
|-----------|-------------|
| **Z-score** | Fires when weather deviates beyond a threshold (default 2 sigma) from its rolling average. Direction is set by the statistical relationship: if hot weather correlates with higher prices, extreme heat generates a long signal. |
| **HMM regime detector** | Fits a 2-state Hidden Markov Model to identify "extreme weather" vs "normal weather" regimes. Signals fire only during extreme regimes -- the model decides the threshold, not an arbitrary cutoff. Requires `pip install tradewind[hmm]`. |
| **Ensemble scorer** | Combines signals from all generators, weighting each by the strength of its statistical evidence. A signal that z-score and HMM both agree on is much more trustworthy than one from a single source. |

## Plugin system

tradewind uses a registry + entry point system. You can extend it with
custom data sources, statistical tests, validators, signal generators,
and reporters.

### Writing a custom statistical test

```python
# my_plugin/custom_test.py
from tradewind.types import AlignedPair, TestResult, p_value_to_confidence

class MyCustomTest:
    @property
    def name(self) -> str:
        return "my_custom_test"

    @property
    def description(self) -> str:
        return "A custom test measuring something specific."

    def run(self, pair: AlignedPair, **kwargs) -> TestResult:
        weather = pair.weather.series.values
        price = pair.price.series.values
        # ... your analysis here ...
        return TestResult(
            test_name=self.name,
            statistic=0.42,
            p_value=0.03,
            confidence=p_value_to_confidence(0.03),
        )

    def minimum_observations(self) -> int:
        return 30
```

### Registering via entry points

In your package's `pyproject.toml`:

```toml
[project.entry-points."tradewind.tests"]
my_custom_test = "my_plugin.custom_test:MyCustomTest"
```

### Registering manually in code

```python
from tradewind.analysis import tests
from my_plugin.custom_test import MyCustomTest

tests.register("my_custom_test", MyCustomTest())
```

See [docs/plugin_guide.md](docs/plugin_guide.md) for full examples
covering data sources, tests, validators, and signal generators.

## Project structure

```
src/tradewind/
    __init__.py              Public API: validate(), analyze(), Pipeline, PipelineBuilder
    _version.py              Package version
    config.py                PipelineConfig, commodity tickers, location coords
    types.py                 Core dataclasses: TimeSeries, AlignedPair, TestResult, etc.
    errors.py                Exception hierarchy
    registry.py              Generic plugin registry with entry-point discovery
    analysis/
        protocols.py         StatisticalTest protocol definition
        correlation.py       Pearson, Spearman, Lagged cross-correlation
        causality.py         Granger causality
        information.py       Mutual information, Transfer entropy
        regression.py        Linear regression, Multiple regression
        spectral.py          FFT spectral coherence
        wavelet.py           Discrete wavelet decomposition
    validation/
        walk_forward.py      Expanding-window out-of-sample testing
        monte_carlo.py       Block-permutation significance testing
        multiple_testing.py  Bonferroni / BH FDR correction
        decay.py             Signal decay detection via rolling windows
    signals/
        zscore.py            Z-score threshold signals
        hmm.py               HMM regime detection (optional dep)
        ensemble.py          Weighted ensemble scoring
    data/
        protocols.py         DataSource protocol definition
        weather.py           Open-Meteo API source
        prices.py            Yahoo Finance source
        dataframe.py         User-supplied DataFrame adapter
        alignment.py         Time series alignment
        cleaning.py          Missing data handling, outlier removal
    pipeline/
        builder.py           Fluent PipelineBuilder
        runner.py            Pipeline orchestration engine
    backtest/
        engine.py            Walk-forward backtest simulator
        metrics.py           Sharpe, drawdown, return calculations
        benchmark.py         Buy-and-hold benchmark
    report/
        terminal.py          Rich terminal output
        json_export.py       JSON reporter
        csv_export.py        CSV reporter
        charts.py            Matplotlib chart export
    cli/
        main.py              Click CLI entry point
```

## Development

```bash
git clone https://github.com/developerannaliese/tradewind.git
cd tradewind
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,hmm,wavelet]"

# Run tests
pytest

# Run linter
ruff check src/ tests/

# Type check
mypy src/tradewind/
```

## License

MIT
