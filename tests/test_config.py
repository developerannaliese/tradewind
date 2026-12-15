"""Tests for tradewind.config — ticker/location resolution and PipelineConfig."""

from __future__ import annotations

import pytest

from tradewind.config import (
    COMMODITY_TICKERS,
    PipelineConfig,
    resolve_location,
    resolve_ticker,
)
from tradewind.errors import ConfigError


# ---------------------------------------------------------------------------
# resolve_ticker
# ---------------------------------------------------------------------------


class TestResolveTicker:
    def test_resolve_ticker_exact(self):
        assert resolve_ticker("coffee") == "KC=F"

    def test_resolve_ticker_case_insensitive(self):
        assert resolve_ticker("COFFEE") == "KC=F"

    def test_resolve_ticker_alias(self):
        assert resolve_ticker("arabica") == "KC=F"

    def test_resolve_ticker_unknown_raises(self):
        with pytest.raises(ConfigError, match="Unknown commodity"):
            resolve_ticker("unobtainium")


# ---------------------------------------------------------------------------
# resolve_location
# ---------------------------------------------------------------------------


class TestResolveLocation:
    def test_resolve_location_exact(self):
        lat, lon = resolve_location("São Paulo, Brazil")
        assert lat == pytest.approx(-23.5505)
        assert lon == pytest.approx(-46.6333)

    def test_resolve_location_partial(self):
        lat, lon = resolve_location("São Paulo")
        assert lat == pytest.approx(-23.5505)
        assert lon == pytest.approx(-46.6333)

    def test_resolve_location_case_insensitive(self):
        lat, lon = resolve_location("chicago, usa")
        assert lat == pytest.approx(41.8781)
        assert lon == pytest.approx(-87.6298)

    def test_resolve_location_unknown_raises(self):
        with pytest.raises(ConfigError, match="Unknown location"):
            resolve_location("Atlantis")


# ---------------------------------------------------------------------------
# PipelineConfig
# ---------------------------------------------------------------------------


class TestPipelineConfig:
    def test_pipeline_config_defaults(self):
        cfg = PipelineConfig()
        assert cfg.frequency == "D"
        assert cfg.max_lag == 30
        assert cfg.significance_level == 0.05
        assert cfg.run_backtest is True
        assert cfg.weather_source == "openmeteo"
        assert cfg.price_source == "yahoo"
        assert cfg.n_permutations == 10_000
        assert cfg.walk_forward_windows == 5
        assert cfg.start_date is None
        assert cfg.end_date is None


# ---------------------------------------------------------------------------
# COMMODITY_TICKERS coverage
# ---------------------------------------------------------------------------


class TestCommodityTickers:
    def test_commodity_tickers_has_common(self):
        for name in ("coffee", "wheat", "corn", "gold"):
            assert name in COMMODITY_TICKERS, f"{name!r} missing from COMMODITY_TICKERS"
