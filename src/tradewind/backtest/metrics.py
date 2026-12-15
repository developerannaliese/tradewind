"""Performance metrics for backtest evaluation.

All return/drawdown figures are expressed as decimals (0.15 = 15%).
Annualization assumes 252 trading days per year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR: int = 252


def total_return(equity_curve: pd.Series) -> float:
    """Cumulative return over the backtest period.

    Formula::

        total_return = equity_curve[-1] / equity_curve[0] - 1

    Args:
        equity_curve: Daily portfolio value series (starting at 1.0 by
                      convention, though any starting value works).

    Returns:
        Cumulative return as a decimal (e.g. 0.25 means 25%).
    """
    return float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1)


def sharpe_ratio(
    daily_returns: pd.Series,
    risk_free_rate: float = 0.0,
) -> float:
    """Annualised Sharpe ratio.

    Formula::

        sharpe = (mean(daily_excess_return) / std(daily_returns)) * sqrt(252)

    where ``daily_excess_return = daily_return - risk_free_rate / 252``.

    Args:
        daily_returns:  Series of daily portfolio returns.
        risk_free_rate: Annualised risk-free rate as a decimal (default 0.0).

    Returns:
        Annualised Sharpe ratio, or 0.0 if the standard deviation of returns
        is zero (no variability).
    """
    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess = daily_returns - daily_rf
    std = float(excess.std())
    if std == 0.0:
        return 0.0
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(equity_curve: pd.Series) -> float:
    """Largest peak-to-trough decline in the equity curve.

    Formula::

        running_max = equity_curve.cummax()
        drawdowns   = (equity_curve - running_max) / running_max
        max_dd      = abs(min(drawdowns))

    Args:
        equity_curve: Daily portfolio value series.

    Returns:
        Maximum drawdown as a positive decimal (e.g. 0.20 means a 20%
        peak-to-trough decline).
    """
    running_max = equity_curve.cummax()
    drawdowns = (equity_curve - running_max) / running_max
    return float(abs(drawdowns.min()))


def win_rate(trades: pd.DataFrame) -> float:
    """Fraction of trades with positive P&L.

    Formula::

        win_rate = count(trades where pnl > 0) / total_trades

    Args:
        trades: DataFrame with at least a ``pnl`` column.

    Returns:
        Win rate in [0.0, 1.0], or 0.0 if no trades were executed.
    """
    if trades.empty:
        return 0.0
    return float((trades["pnl"] > 0).sum() / len(trades))


def calmar_ratio(
    equity_curve: pd.Series,
    daily_returns: pd.Series,
) -> float:
    """Calmar ratio: annualised return divided by maximum drawdown.

    Formula::

        annualised_return = total_return * (252 / n_days)
        calmar = annualised_return / max_drawdown

    A higher Calmar means more return per unit of worst-case drawdown risk.

    Args:
        equity_curve:  Daily portfolio value series.
        daily_returns: Series of daily portfolio returns (used to count trading
                       days for annualisation).

    Returns:
        Calmar ratio, or 0.0 if the maximum drawdown is zero.
    """
    mdd = max_drawdown(equity_curve)
    if mdd == 0.0:
        return 0.0
    tr = total_return(equity_curve)
    n_days = len(daily_returns)
    if n_days == 0:
        return 0.0
    annualised = tr * (TRADING_DAYS_PER_YEAR / n_days)
    return float(annualised / mdd)
