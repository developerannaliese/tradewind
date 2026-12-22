"""Data sources for tradewind: weather APIs, price feeds, and BYO adapters.

Built-in sources are registered automatically when this package is imported.
Third-party sources register via entry points in ``tradewind.data_sources``.
"""

from tradewind.data.alignment import align
from tradewind.data.cleaning import clean_series, ensure_stationary
from tradewind.data.dataframe import DataFrameSource
from tradewind.data.prices import YahooFinanceSource
from tradewind.data.weather import OpenMeteoSource
from tradewind.registry import Registry

#: Global registry of data sources.
sources: Registry = Registry("tradewind.data_sources")

# Register built-in sources.
sources.register("openmeteo", OpenMeteoSource())
sources.register("yahoo", YahooFinanceSource())

__all__ = [
    "OpenMeteoSource",
    "YahooFinanceSource",
    "DataFrameSource",
    "align",
    "clean_series",
    "ensure_stationary",
    "sources",
]
