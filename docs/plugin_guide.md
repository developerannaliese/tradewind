# Plugin Guide

tradewind is built on a registry system that makes every major component
replaceable. You can add your own data sources, statistical tests,
validators, signal generators, and reporters without modifying tradewind
itself.

There are two ways to register a plugin:

1. **Entry points** in `pyproject.toml` -- discovered automatically at
   import time. Best for distributable packages.
2. **Manual registration** in code -- call `registry.register()` before
   running the pipeline. Best for one-off scripts and notebooks.

---

## 1. Writing a custom DataSource

A data source fetches time series data for the pipeline. It must satisfy
the `DataSource` protocol defined in `tradewind.data.protocols`.

### Full example

```python
# my_plugin/noaa_source.py
"""Data source that fetches weather data from the NOAA Climate Data API."""

from __future__ import annotations

from datetime import date

import httpx
import pandas as pd

from tradewind.errors import DataError, InsufficientDataError
from tradewind.types import TimeSeries


class NOAAWeatherSource:
    """Fetch daily weather observations from the NOAA Climate Data Online API.

    Requires a NOAA API token set via the NOAA_API_TOKEN environment variable
    or passed at construction time.
    """

    def __init__(self, api_token: str | None = None) -> None:
        import os
        self._token = api_token or os.environ.get("NOAA_API_TOKEN", "")
        if not self._token:
            raise DataError(
                "NOAAWeatherSource requires a NOAA API token. "
                "Set the NOAA_API_TOKEN environment variable or pass api_token."
            )
        self._base_url = "https://www.ncdc.noaa.gov/cdo-web/api/v2"

    @property
    def name(self) -> str:
        return "noaa"

    def fetch(
        self,
        identifier: str,
        start_date: date | None = None,
        end_date: date | None = None,
        **kwargs: object,
    ) -> TimeSeries:
        """Fetch daily observations for a NOAA station ID.

        Parameters
        ----------
        identifier:
            A NOAA station ID (e.g. "GHCND:USW00094846" for Chicago O'Hare).
        start_date:
            Start of the requested range. Defaults to 5 years ago.
        end_date:
            End of the requested range. Defaults to today.
        **kwargs:
            datatype: NOAA data type ID (default "TMAX").
        """
        datatype = str(kwargs.get("datatype", "TMAX"))
        end = end_date or date.today()
        start = start_date or date(end.year - 5, end.month, end.day)

        response = httpx.get(
            f"{self._base_url}/data",
            headers={"token": self._token},
            params={
                "datasetid": "GHCND",
                "stationid": identifier,
                "datatypeid": datatype,
                "startdate": start.isoformat(),
                "enddate": end.isoformat(),
                "units": "metric",
                "limit": 1000,
            },
        )
        response.raise_for_status()

        results = response.json().get("results", [])
        if len(results) < 30:
            raise InsufficientDataError(
                f"NOAA returned only {len(results)} observations for "
                f"{identifier}, need at least 30."
            )

        dates = [r["date"][:10] for r in results]
        values = [r["value"] for r in results]

        series = pd.Series(
            values,
            index=pd.DatetimeIndex(dates),
            name=datatype,
        )

        return TimeSeries(
            name=datatype,
            series=series,
            unit="celsius",
            source=self.name,
            metadata={"station_id": identifier},
        )

    def supports(self, identifier: str) -> bool:
        """Return True if identifier looks like a NOAA station ID."""
        return identifier.startswith("GHCND:")
```

### What the protocol requires

Your class must have:

- **`name` property** -- a short string identifier (shown in logs and reports).
- **`fetch()` method** -- takes an identifier string, optional start/end dates,
  and **kwargs. Returns a `TimeSeries` instance with a `DatetimeIndex`.
- **`supports()` method** -- returns `True` if the source can handle the
  given identifier. Used for auto-routing when multiple sources are
  registered.

Raise `DataError` for recoverable fetch failures and
`InsufficientDataError` when the source returns too few data points.

---

## 2. Writing a custom StatisticalTest

A statistical test evaluates the relationship between aligned weather
and price series. It must satisfy the `StatisticalTest` protocol defined
in `tradewind.analysis.protocols`.

### Full example

```python
# my_plugin/dtw_test.py
"""Statistical test using Dynamic Time Warping distance."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import euclidean

from tradewind.types import AlignedPair, Confidence, TestResult, p_value_to_confidence


def _dtw_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Compute the Dynamic Time Warping distance between two 1-D series."""
    n, m = len(x), len(y)
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(x[i - 1] - y[j - 1])
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i - 1, j],
                dtw_matrix[i, j - 1],
                dtw_matrix[i - 1, j - 1],
            )

    return float(dtw_matrix[n, m])


class DTWTest:
    """Dynamic Time Warping similarity test.

    Measures the shape similarity between weather and price series,
    allowing for non-linear time warping. A low DTW distance means
    the two series follow similar patterns even if the timing is
    slightly off.

    Significance is assessed via permutation: shuffle the weather
    series 1000 times and check whether the real DTW distance is
    unusually low.
    """

    @property
    def name(self) -> str:
        return "dtw_similarity"

    @property
    def description(self) -> str:
        return (
            "Dynamic Time Warping distance measuring shape similarity "
            "between weather and price series."
        )

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        n_permutations = int(kwargs.get("n_permutations", 1000))

        weather = pair.weather.series.values.astype(float)
        price = pair.price.series.values.astype(float)

        # Normalize both series to [0, 1] for comparable DTW distances.
        def normalize(x: np.ndarray) -> np.ndarray:
            x_min, x_max = x.min(), x.max()
            if x_max - x_min < 1e-12:
                return np.zeros_like(x)
            return (x - x_min) / (x_max - x_min)

        w_norm = normalize(weather)
        p_norm = normalize(price)

        # Observed DTW distance.
        observed_dtw = _dtw_distance(w_norm, p_norm)

        # Permutation test: shuffle weather, recompute DTW.
        rng = np.random.default_rng(seed=42)
        permuted_dtw = np.empty(n_permutations)
        for i in range(n_permutations):
            shuffled = rng.permutation(w_norm)
            permuted_dtw[i] = _dtw_distance(shuffled, p_norm)

        # p-value: fraction of permuted distances <= observed (lower is more similar).
        p_value = float(np.mean(permuted_dtw <= observed_dtw))

        # Effect size: how many std devs below the permuted mean.
        permuted_std = float(np.std(permuted_dtw))
        effect_size = 0.0
        if permuted_std > 0:
            effect_size = (float(np.mean(permuted_dtw)) - observed_dtw) / permuted_std

        return TestResult(
            test_name=self.name,
            statistic=observed_dtw,
            p_value=p_value,
            confidence=p_value_to_confidence(p_value, effect_size=effect_size),
            effect_size=effect_size,
            details={
                "dtw_distance": observed_dtw,
                "n_permutations": n_permutations,
                "permuted_mean": float(np.mean(permuted_dtw)),
                "permuted_std": permuted_std,
            },
        )

    def minimum_observations(self) -> int:
        return 50
```

### What the protocol requires

Your class must have:

- **`name` property** -- short string identifier for the test.
- **`description` property** -- one-line human-readable description.
- **`run()` method** -- takes an `AlignedPair` and **kwargs, returns a
  `TestResult` with at minimum `test_name`, `statistic`, `p_value`,
  and `confidence`.
- **`minimum_observations()` method** -- returns the minimum number of
  data points needed for the test to be valid.

Use `p_value_to_confidence()` to convert your p-value into a
`Confidence` enum value. It accounts for both statistical significance
and effect size.

---

## 3. Registering via entry points

Entry points are the standard Python mechanism for plugin discovery.
When tradewind's registries call `discover()`, they load every entry
point in their group and register the result.

### In your package's pyproject.toml

```toml
[project.entry-points."tradewind.data_sources"]
noaa = "my_plugin.noaa_source:NOAAWeatherSource"

[project.entry-points."tradewind.tests"]
dtw_similarity = "my_plugin.dtw_test:DTWTest"
```

The entry point value must be a dotted path to a **class** (not an
instance). tradewind will call `ep.load()` which returns the class,
then register it. The entry point name becomes the registry key.

### Available entry point groups

| Group                            | What it registers     |
|----------------------------------|-----------------------|
| `tradewind.data_sources`        | Data sources          |
| `tradewind.tests`               | Statistical tests     |
| `tradewind.validators`          | Validation methods    |
| `tradewind.signal_generators`   | Signal generators     |
| `tradewind.reporters`           | Output reporters      |

### How discovery works

Each `Registry` instance is initialized with an entry point group name.
When `registry.discover()` is called, it uses
`importlib.metadata.entry_points(group=...)` to find all installed
packages that advertise plugins for that group. Each entry point is
loaded and registered under its declared name.

Built-in plugins are registered at import time (not via entry points),
so they are always available even before `discover()` is called.

---

## 4. Registering manually in code

For scripts, notebooks, or quick experiments where you do not want to
create a full package with entry points, register directly:

### Data source

```python
from tradewind.data import sources
from my_plugin.noaa_source import NOAAWeatherSource

sources.register("noaa", NOAAWeatherSource(api_token="your-token"))
```

### Statistical test

```python
from tradewind.analysis import tests
from my_plugin.dtw_test import DTWTest

tests.register("dtw_similarity", DTWTest())
```

### Validator

```python
from tradewind.validation import validators

class MyValidator:
    @property
    def name(self) -> str:
        return "my_validator"

    @property
    def description(self) -> str:
        return "Custom validation logic."

    def validate(self, pair, test, result, **kwargs):
        # Your validation logic here.
        from tradewind.types import ValidationResult
        return ValidationResult(
            method=self.name,
            is_robust=result.p_value < 0.01,
            original_result=result,
        )

validators.register("my_validator", MyValidator())
```

### Signal generator

```python
from tradewind.signals import generators

class MySignalGenerator:
    @property
    def name(self) -> str:
        return "my_signals"

    @property
    def description(self) -> str:
        return "Custom signal generation logic."

    def generate(self, pair, test_results):
        # Your signal logic here.
        return []

generators.register("my_signals", MySignalGenerator())
```

### Using registered plugins

Once registered (by either method), plugins are available everywhere:

```python
from tradewind import PipelineBuilder

report = (
    PipelineBuilder()
    .with_weather("noaa", "GHCND:USW00094846")  # your custom source
    .with_prices("yahoo", "ZC=F")
    .add_test("dtw_similarity")                   # your custom test
    .add_test("pearson")                           # built-in test
    .run()
)
```

The CLI `list-*` commands will also show your registered plugins:

```bash
tradewind list-tests
tradewind list-sources
```
