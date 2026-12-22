"""Walk-forward trade simulation engine.

Simulates trading based on weather signals against historical price data.
This is intentionally simple — it answers "would this signal have made money?"
not "what's the optimal trading strategy?" A complex backtest engine invites
overfitting, which is exactly what tradewind is designed to prevent.
"""

from __future__ import annotations

import logging

import pandas as pd

from tradewind.backtest.metrics import (
    calmar_ratio,
    max_drawdown,
    sharpe_ratio,
    total_return,
    win_rate,
)
from tradewind.types import AlignedPair, BacktestResult, Signal, SignalDirection

logger = logging.getLogger(__name__)


def simulate(
    pair: AlignedPair,
    signals: list[Signal],
    commission_pct: float = 0.0010,
    slippage_pct: float = 0.0005,
    **kwargs,
) -> BacktestResult:
    """Run a walk-forward trade simulation over aligned price data.

    For each trading day, the engine looks up whether a signal exists for that
    date.  If a signal is present its direction sets the position; otherwise the
    previous position carries forward.  Daily returns are computed as
    ``position * price_return`` and compounded into an equity curve.

    Realistic costs are deducted on every position change:

    - **Commission**: percentage of notional value charged per trade
      (default 0.10% = 10 basis points, typical for commodity futures).
    - **Slippage**: estimated market impact as a percentage of price
      (default 0.05% = 5 basis points).

    Both costs are applied on entry AND exit (round-trip cost = 2x).

    Args:
        pair:           Aligned weather/price pair.
        signals:        Chronologically ordered trading signals.
        commission_pct: Commission per trade as a decimal (0.001 = 0.10%).
        slippage_pct:   Slippage per trade as a decimal (0.0005 = 0.05%).
        **kwargs:       Additional metadata stored in BacktestResult.details.

    Returns:
        A :class:`BacktestResult` summarising returns, risk metrics, the equity
        curve, and individual trades.
    """
    prices: pd.Series = pair.price.series
    dates = prices.index
    cost_per_trade = commission_pct + slippage_pct  # applied on each position change

    # Build a lookup: date -> SignalDirection.
    # Normalise signal timestamps to pd.Timestamp so they match the
    # price index regardless of whether signals carry datetime or
    # pd.Timestamp objects.
    signal_map: dict[pd.Timestamp, SignalDirection] = {
        pd.Timestamp(sig.timestamp): sig.direction for sig in signals
    }

    # --- Walk through each day and determine positions -----------------------
    positions: list[int] = []
    position = 0  # start flat

    for dt in dates:
        lookup_key = dt
        if lookup_key in signal_map:
            direction = signal_map[lookup_key]
            if direction is SignalDirection.LONG:
                position = 1
            elif direction is SignalDirection.SHORT:
                position = -1
            else:
                position = 0
        positions.append(position)

    positions_series = pd.Series(positions, index=dates, dtype=float)

    # --- Compute daily returns with transaction costs ------------------------
    price_returns = prices.pct_change().fillna(0.0)
    daily_returns = positions_series * price_returns

    # Deduct costs on every position change (entry, exit, or reversal).
    position_changes = positions_series.diff().fillna(positions_series.iloc[0]).abs()
    # A change from +1 to -1 is a change of 2 (close long + open short).
    # Normalise: any non-zero change incurs cost proportional to the change size.
    trade_costs = position_changes * cost_per_trade
    daily_returns = daily_returns - trade_costs

    total_costs = float(trade_costs.sum())

    # --- Equity curve --------------------------------------------------------
    equity_curve = (1.0 + daily_returns).cumprod()
    equity_curve.name = "equity"

    # --- Build trades DataFrame ----------------------------------------------
    trades = _build_trades(dates, positions_series, prices, cost_per_trade)

    # --- Benchmark: buy-and-hold return --------------------------------------
    benchmark_return = float(prices.iloc[-1] / prices.iloc[0] - 1)

    # --- Aggregate metrics ---------------------------------------------------
    tr = total_return(equity_curve)
    sr = sharpe_ratio(daily_returns)
    mdd = max_drawdown(equity_curve)
    wr = win_rate(trades)
    n_trades = len(trades)
    cr = calmar_ratio(equity_curve, daily_returns)

    logger.info(
        "Backtest complete: %d trades, total_return=%.4f, sharpe=%.2f, "
        "max_dd=%.4f, win_rate=%.2f, benchmark=%.4f, total_costs=%.4f",
        n_trades,
        tr,
        sr,
        mdd,
        wr,
        benchmark_return,
        total_costs,
    )

    return BacktestResult(
        total_return=tr,
        sharpe_ratio=sr,
        max_drawdown=mdd,
        win_rate=wr,
        n_trades=n_trades,
        benchmark_return=benchmark_return,
        equity_curve=equity_curve,
        trades=trades,
        details={
            "calmar_ratio": cr,
            "commission_pct": commission_pct,
            "slippage_pct": slippage_pct,
            "total_costs": total_costs,
            "cost_per_trade": cost_per_trade,
            **kwargs,
        },
    )


def _build_trades(
    dates: pd.DatetimeIndex,
    positions: pd.Series,
    prices: pd.Series,
    cost_per_trade: float = 0.0,
) -> pd.DataFrame:
    """Extract individual trades from a position series.

    A *trade* is a contiguous run of the same non-zero position direction.
    Transitions between LONG and SHORT count as closing one trade and opening
    another.  Periods where position == 0 (FLAT) are gaps between trades.

    Args:
        dates:          The DatetimeIndex of the price series.
        positions:      Series of position values (+1, -1, or 0) aligned to *dates*.
        prices:         Price series aligned to *dates*.
        cost_per_trade: Commission + slippage as a decimal, applied on entry and exit.

    Returns:
        DataFrame with columns: entry_date, exit_date, direction, entry_price,
        exit_price, pnl, return_pct, cost.  Empty DataFrame (with correct
        columns) if there are no trades.
    """
    columns = [
        "entry_date",
        "exit_date",
        "direction",
        "entry_price",
        "exit_price",
        "pnl",
        "return_pct",
        "cost",
    ]

    if len(positions) == 0:
        return pd.DataFrame(columns=columns)

    trades: list[dict] = []
    in_trade = False
    entry_date = None
    entry_price = 0.0
    current_direction = 0

    for i, dt in enumerate(dates):
        pos = int(positions.iloc[i])
        price = float(prices.iloc[i])

        if in_trade:
            # Check if position changed (trade ended or reversed).
            if pos != current_direction:
                # Close the current trade at previous day's price.
                prev_price = float(prices.iloc[i - 1]) if i > 0 else price
                direction_label = "long" if current_direction == 1 else "short"
                round_trip_cost = entry_price * cost_per_trade + prev_price * cost_per_trade
                pnl = (prev_price - entry_price) * current_direction - round_trip_cost
                if entry_price != 0:
                    gross_return = (prev_price / entry_price - 1) * current_direction
                else:
                    gross_return = 0.0
                return_pct = gross_return - (2 * cost_per_trade)
                trades.append(
                    {
                        "entry_date": entry_date,
                        "exit_date": dates[i - 1] if i > 0 else dt,
                        "direction": direction_label,
                        "entry_price": entry_price,
                        "exit_price": prev_price,
                        "pnl": pnl,
                        "return_pct": return_pct,
                        "cost": round_trip_cost,
                    }
                )
                in_trade = False

        if not in_trade and pos != 0:
            # Open a new trade.
            in_trade = True
            entry_date = dt
            entry_price = price
            current_direction = pos

    # Close any trade still open at the end of the series.
    if in_trade:
        last_price = float(prices.iloc[-1])
        direction_label = "long" if current_direction == 1 else "short"
        round_trip_cost = entry_price * cost_per_trade + last_price * cost_per_trade
        pnl = (last_price - entry_price) * current_direction - round_trip_cost
        if entry_price != 0:
            gross_return = (last_price / entry_price - 1) * current_direction
        else:
            gross_return = 0.0
        return_pct = gross_return - (2 * cost_per_trade)
        trades.append(
            {
                "entry_date": entry_date,
                "exit_date": dates[-1],
                "direction": direction_label,
                "entry_price": entry_price,
                "exit_price": last_price,
                "pnl": pnl,
                "return_pct": return_pct,
                "cost": round_trip_cost,
            }
        )

    return pd.DataFrame(trades, columns=columns)
