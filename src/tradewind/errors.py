"""Exception hierarchy for tradewind.

All tradewind exceptions inherit from TradewindError so callers
can catch everything with a single except clause, or be specific.
"""


class TradewindError(Exception):
    """Base exception for all tradewind errors."""


# ---------------------------------------------------------------------------
# Data-related errors
# ---------------------------------------------------------------------------

class DataError(TradewindError):
    """Error raised when fetching or processing data."""


class InsufficientDataError(DataError):
    """Not enough data points are available for the requested analysis."""


class SourceNotFoundError(DataError):
    """The requested data source is not registered."""


class AlignmentError(DataError):
    """Two series could not be aligned (e.g. no overlapping dates)."""


# ---------------------------------------------------------------------------
# Test / validation / config errors
# ---------------------------------------------------------------------------

class TestError(TradewindError):
    """A statistical test failed to run."""


class ValidationError(TradewindError):
    """A validation procedure failed."""


class ConfigError(TradewindError):
    """Invalid or incomplete configuration."""
