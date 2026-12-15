"""Tests for tradewind.backtest.metrics -- return, risk, and trade-quality metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradewind.backtest.metrics import max_drawdown, sharpe_ratio, total_return, win_rate


# ---------------------------------------------------------------------------
# total_return
# ---------------------------------------------------------------------------


class TestTotalReturn:
    def test_total_return(self):
        """Equity curve from 1.0 to 1.5 gives 0.5 (50% return)."""
        eq = pd.Series([1.0, 1.1, 1.3, 1.5])
        assert total_return(eq) == pytest.approx(0.5)

    def test_total_return_negative(self):
        """Equity curve from 1.0 to 0.8 gives -0.2 (-20% return)."""
        eq = pd.Series([1.0, 0.95, 0.85, 0.8])
        assert total_return(eq) == pytest.approx(-0.2)


# ---------------------------------------------------------------------------
# sharpe_ratio
# ---------------------------------------------------------------------------


class TestSharpeRatio:
    def test_sharpe_ratio_positive(self):
        """Daily returns with positive mean should give a positive Sharpe."""
        rng = np.random.default_rng(42)
        # Positive mean + noise -> positive Sharpe
        daily = pd.Series(rng.normal(loc=0.001, scale=0.01, size=252))
        sr = sharpe_ratio(daily)
        assert sr > 0.0

    def test_sharpe_ratio_zero_std(self):
        """Constant returns (zero std) should give 0.0."""
        # All-zero returns guarantee std == 0.0 exactly (no float rounding).
        daily = pd.Series([0.0] * 100)
        assert sharpe_ratio(daily) == 0.0


# ---------------------------------------------------------------------------
# max_drawdown
# ---------------------------------------------------------------------------


class TestMaxDrawdown:
    def test_max_drawdown(self):
        """Equity [1, 1.2, 0.8, 1.0] has drawdown of (1.2 - 0.8)/1.2 ~ 0.333."""
        eq = pd.Series([1.0, 1.2, 0.8, 1.0])
        mdd = max_drawdown(eq)
        assert mdd == pytest.approx(1 / 3, abs=0.01)

    def test_max_drawdown_no_drawdown(self):
        """Monotonically increasing equity gives 0.0 drawdown."""
        eq = pd.Series([1.0, 1.1, 1.2, 1.3, 1.4])
        assert max_drawdown(eq) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# win_rate
# ---------------------------------------------------------------------------


class TestWinRate:
    def test_win_rate(self):
        """3 wins and 1 loss gives win rate of 0.75."""
        trades = pd.DataFrame({"pnl": [10.0, 5.0, -3.0, 2.0]})
        assert win_rate(trades) == pytest.approx(0.75)

    def test_win_rate_no_trades(self):
        """Empty DataFrame gives 0.0."""
        trades = pd.DataFrame({"pnl": []})
        assert win_rate(trades) == 0.0
