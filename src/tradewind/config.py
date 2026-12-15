"""Configuration constants and helpers for the tradewind engine.

Provides commodity ticker mappings, geographic locations relevant to
commodity markets, weather variable definitions, the ``PipelineConfig``
dataclass, and convenience functions for resolving user-supplied names
to canonical values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Sequence

from tradewind.errors import ConfigError

# ---------------------------------------------------------------------------
# Commodity tickers (Yahoo Finance symbols)
# ---------------------------------------------------------------------------

COMMODITY_TICKERS: dict[str, str] = {
    "coffee": "KC=F",
    "wheat": "ZW=F",
    "corn": "ZC=F",
    "soybeans": "ZS=F",
    "sugar": "SB=F",
    "cocoa": "CC=F",
    "cotton": "CT=F",
    "natural-gas": "NG=F",
    "crude-oil": "CL=F",
    "heating-oil": "HO=F",
    "orange-juice": "OJ=F",
    "lumber": "LBS=F",
    "rice": "ZR=F",
    "oats": "ZO=F",
    "gold": "GC=F",
    "silver": "SI=F",
    "copper": "HG=F",
    "platinum": "PL=F",
    "palladium": "PA=F",
    "lean-hogs": "HE=F",
    "live-cattle": "LE=F",
    "feeder-cattle": "GF=F",
}

#: Common aliases that map to canonical commodity names.
_COMMODITY_ALIASES: dict[str, str] = {
    "arabica": "coffee",
    "robusta": "coffee",
    "nat-gas": "natural-gas",
    "natgas": "natural-gas",
    "ng": "natural-gas",
    "wti": "crude-oil",
    "oil": "crude-oil",
    "brent": "crude-oil",
    "oj": "orange-juice",
    "soy": "soybeans",
    "soybean": "soybeans",
    "hogs": "lean-hogs",
    "cattle": "live-cattle",
    "feeders": "feeder-cattle",
}

# ---------------------------------------------------------------------------
# Geographic locations (latitude, longitude)
# ---------------------------------------------------------------------------

LOCATIONS: dict[str, tuple[float, float]] = {
    "São Paulo, Brazil": (-23.5505, -46.6333),
    "Minas Gerais, Brazil": (-19.9167, -43.9345),
    "Chicago, USA": (41.8781, -87.6298),
    "Kansas City, USA": (39.0997, -94.5786),
    "Des Moines, USA": (41.5868, -93.6250),
    "Houston, USA": (29.7604, -95.3698),
    "Mumbai, India": (19.0760, 72.8777),
    "Accra, Ghana": (5.6037, -0.1870),
    "Abidjan, Ivory Coast": (5.3600, -4.0083),
    "Lagos, Nigeria": (6.5244, 3.3792),
    "Bangkok, Thailand": (13.7563, 100.5018),
    "Buenos Aires, Argentina": (-34.6037, -58.3816),
    "Winnipeg, Canada": (49.8951, -97.1384),
    "London, UK": (51.5074, -0.1278),
    "New York, USA": (40.7128, -74.0060),
    "Minneapolis, USA": (44.9778, -93.2650),
}

# ---------------------------------------------------------------------------
# Open-Meteo weather variables
# ---------------------------------------------------------------------------

WEATHER_VARIABLES: list[dict[str, str]] = [
    {
        "name": "temperature_2m_mean",
        "description": "Mean daily air temperature at 2 metres above ground (°C).",
    },
    {
        "name": "temperature_2m_max",
        "description": "Maximum daily air temperature at 2 metres above ground (°C).",
    },
    {
        "name": "temperature_2m_min",
        "description": "Minimum daily air temperature at 2 metres above ground (°C).",
    },
    {
        "name": "precipitation_sum",
        "description": "Total daily precipitation including rain, showers, and snow (mm).",
    },
    {
        "name": "rain_sum",
        "description": "Total daily liquid rain (mm), excluding snow.",
    },
    {
        "name": "snowfall_sum",
        "description": "Total daily snowfall water-equivalent (cm).",
    },
    {
        "name": "wind_speed_10m_max",
        "description": "Maximum daily wind speed at 10 metres above ground (km/h).",
    },
    {
        "name": "et0_fao_evapotranspiration",
        "description": (
            "Daily reference evapotranspiration (mm) calculated with the "
            "FAO Penman-Monteith equation."
        ),
    },
    {
        "name": "soil_moisture_0_to_7cm_mean",
        "description": "Mean daily volumetric soil moisture in the 0-7 cm layer (m³/m³).",
    },
    {
        "name": "shortwave_radiation_sum",
        "description": "Total daily shortwave solar radiation (MJ/m²).",
    },
]

# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Runtime configuration for a tradewind analysis pipeline.

    Attributes
    ----------
    weather_source:
        Backend to fetch weather data from.  Currently ``"openmeteo"``
        is the only supported source.
    price_source:
        Backend to fetch commodity price data from.  Currently
        ``"yahoo"`` is the only supported source.
    tests:
        Statistical tests to run.  ``None`` means run all registered
        tests.
    validators:
        Validation procedures to apply.  ``None`` means run all
        registered validators.
    signal_generators:
        Signal generators to use.  ``None`` means run all registered
        generators.
    run_backtest:
        Whether to execute a walk-forward backtest after signal
        generation.
    reporters:
        Output reporters to invoke at the end of the pipeline run.
    start_date:
        Start of the analysis window.  ``None`` lets the pipeline
        choose the earliest date available in both series.
    end_date:
        End of the analysis window.  ``None`` defaults to today.
    frequency:
        Resampling frequency for aligning weather and price data.
        ``"D"`` for daily, ``"W"`` for weekly, ``"M"`` for monthly.
    max_lag:
        Maximum number of periods to test when searching for
        lagged weather-price relationships.
    n_permutations:
        Number of permutations to use in permutation tests.
    walk_forward_windows:
        Number of expanding/rolling windows for the walk-forward
        backtest.
    significance_level:
        p-value threshold below which a signal is deemed statistically
        significant.
    """

    weather_source: str = "openmeteo"
    price_source: str = "yahoo"
    tests: list[str] | None = None
    validators: list[str] | None = None
    signal_generators: list[str] | None = None
    run_backtest: bool = True
    reporters: list[str] = field(default_factory=lambda: ["terminal"])
    start_date: date | None = None
    end_date: date | None = None
    frequency: str = "D"
    max_lag: int = 30
    n_permutations: int = 10_000
    walk_forward_windows: int = 5
    significance_level: float = 0.05


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def resolve_ticker(commodity: str) -> str:
    """Return the Yahoo Finance ticker for *commodity*.

    The lookup is case-insensitive and supports common aliases
    (e.g. ``"arabica"`` resolves to the coffee ticker).

    Parameters
    ----------
    commodity:
        A commodity name or alias.

    Returns
    -------
    str
        The Yahoo Finance futures ticker symbol.

    Raises
    ------
    ConfigError
        If *commodity* does not match any known name or alias.
    """
    key = commodity.strip().lower()

    # Direct match first.
    if key in COMMODITY_TICKERS:
        return COMMODITY_TICKERS[key]

    # Try aliases.
    canonical = _COMMODITY_ALIASES.get(key)
    if canonical is not None:
        return COMMODITY_TICKERS[canonical]

    available = ", ".join(sorted(COMMODITY_TICKERS))
    raise ConfigError(
        f"Unknown commodity {commodity!r}. "
        f"Available commodities: {available}"
    )


def resolve_location(location: str) -> tuple[float, float]:
    """Return ``(latitude, longitude)`` for the named *location*.

    The lookup is case-insensitive and supports partial matches so that
    ``"São Paulo"`` or ``"sao paulo"`` both resolve correctly.

    Parameters
    ----------
    location:
        A human-readable location name (or unambiguous substring).

    Returns
    -------
    tuple[float, float]
        ``(latitude, longitude)`` for the location.

    Raises
    ------
    ConfigError
        If *location* does not match any known location, or matches
        more than one location ambiguously.
    """
    query = location.strip().lower()

    # Exact (case-insensitive) match first.
    for name, coords in LOCATIONS.items():
        if name.lower() == query:
            return coords

    # Partial / substring match.
    matches: list[tuple[str, tuple[float, float]]] = []
    for name, coords in LOCATIONS.items():
        if query in name.lower():
            matches.append((name, coords))

    if len(matches) == 1:
        return matches[0][1]

    if len(matches) > 1:
        names = ", ".join(m[0] for m in matches)
        raise ConfigError(
            f"Ambiguous location {location!r}: matches {names}. "
            "Please be more specific."
        )

    available = ", ".join(sorted(LOCATIONS))
    raise ConfigError(
        f"Unknown location {location!r}. "
        f"Available locations: {available}"
    )
