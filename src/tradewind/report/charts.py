"""Matplotlib chart reporter for tradewind.

Generates a four-panel figure summarising the analysis:

1. Weather + Price time series (dual y-axes).
2. Lagged cross-correlation bar chart.
3. Signal overlay on the price chart.
4. Equity curve vs benchmark.

Panels that lack sufficient data display a centred "No data" label instead
of an empty axes.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from tradewind.types import AnalysisReport, SignalDirection

logger = logging.getLogger(__name__)

_STYLE = "seaborn-v0_8-whitegrid"


def _apply_style() -> None:
    """Apply matplotlib style, falling back to default if unavailable."""
    try:
        plt.style.use(_STYLE)
    except OSError:
        logger.debug("Style %r not found; using default.", _STYLE)


def _no_data(ax: plt.Axes, label: str = "No data") -> None:
    """Draw a centred 'No data' message on *ax* and hide tick marks."""
    ax.text(
        0.5,
        0.5,
        label,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=14,
        color="grey",
    )
    ax.set_xticks([])
    ax.set_yticks([])


class ChartReporter:
    """Render an :class:`AnalysisReport` as a four-panel matplotlib figure.

    The figure is saved to disk and the file path is returned.  If a panel's
    data is missing or empty, that panel shows a "No data" placeholder.
    """

    @property
    def name(self) -> str:  # noqa: D401
        """Reporter identifier."""
        return "charts"

    def render(self, report: AnalysisReport, **kwargs: Any) -> str:
        """Generate the chart and save it to *output_path*.

        Parameters
        ----------
        report:
            A populated :class:`AnalysisReport`.
        output_path:
            Destination file path.  Defaults to ``"tradewind_report.png"``.
        dpi:
            Resolution in dots-per-inch.  Defaults to ``150``.

        Returns
        -------
        str
            The absolute path to the saved image file.
        """
        output_path: str = str(kwargs.get("output_path", "tradewind_report.png"))
        dpi: int = int(kwargs.get("dpi", 150))

        logger.info("Rendering chart report to %s", output_path)
        _apply_style()

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(
            f"Tradewind: {report.commodity} \u00d7 {report.weather_variable}",
            fontsize=14,
            fontweight="bold",
        )

        self._panel_timeseries(axes[0, 0], report)
        self._panel_xcorr(axes[0, 1], report)
        self._panel_signals(axes[1, 0], report)
        self._panel_equity(axes[1, 1], report)

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        resolved = str(Path(output_path).resolve())
        fig.savefig(resolved, dpi=dpi)
        plt.close(fig)

        logger.info("Chart saved to %s", resolved)
        return resolved

    # ------------------------------------------------------------------
    # Individual panels
    # ------------------------------------------------------------------

    @staticmethod
    def _panel_timeseries(ax: plt.Axes, report: AnalysisReport) -> None:
        """Panel 1 -- Weather and price dual-axis time series."""
        has_weather = (
            report.test_results
            and report.test_results[0].details.get("weather_series") is not None
        )
        has_price = (
            report.test_results
            and report.test_results[0].details.get("price_series") is not None
        )

        # Fall back to signals timestamps + no series data means "No data".
        if not has_weather and not has_price:
            _no_data(ax, "No time-series data")
            ax.set_title("Weather & Price")
            return

        if has_weather:
            weather = report.test_results[0].details["weather_series"]
            ax.plot(weather.index, weather.values, color="steelblue", label="Weather")
            ax.set_ylabel("Weather", color="steelblue")
            ax.tick_params(axis="y", labelcolor="steelblue")

        if has_price:
            price = report.test_results[0].details["price_series"]
            ax2 = ax.twinx()
            ax2.plot(price.index, price.values, color="firebrick", label="Price")
            ax2.set_ylabel("Price", color="firebrick")
            ax2.tick_params(axis="y", labelcolor="firebrick")

        ax.set_title("Weather & Price")

    @staticmethod
    def _panel_xcorr(ax: plt.Axes, report: AnalysisReport) -> None:
        """Panel 2 -- Lagged cross-correlation bar chart."""
        xcorr_result = None
        for tr in report.test_results:
            if tr.test_name == "lagged_xcorr" and "correlations" in tr.details:
                xcorr_result = tr
                break

        if xcorr_result is None:
            _no_data(ax, "No cross-correlation data")
            ax.set_title("Lagged Cross-Correlation")
            return

        correlations = xcorr_result.details["correlations"]
        if isinstance(correlations, dict):
            lags = [int(k) for k in correlations]
            values = [float(v) for v in correlations.values()]
        else:
            _no_data(ax, "No cross-correlation data")
            ax.set_title("Lagged Cross-Correlation")
            return

        colours = ["green" if v >= 0 else "red" for v in values]
        ax.bar(lags, values, color=colours, alpha=0.7)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xlabel("Lag (periods)")
        ax.set_ylabel("Correlation")
        ax.set_title("Lagged Cross-Correlation")

    @staticmethod
    def _panel_signals(ax: plt.Axes, report: AnalysisReport) -> None:
        """Panel 3 -- Signal overlay on the price chart."""
        if not report.signals:
            _no_data(ax, "No signals")
            ax.set_title("Signals")
            return

        # Try to get price series from test details for the background line.
        price_series = None
        for tr in report.test_results:
            if "price_series" in tr.details:
                price_series = tr.details["price_series"]
                break

        timestamps = [s.timestamp for s in report.signals]
        directions = [s.direction for s in report.signals]

        if price_series is not None:
            ax.plot(
                price_series.index,
                price_series.values,
                color="grey",
                alpha=0.5,
                linewidth=0.8,
            )

        for direction, colour, label in [
            (SignalDirection.LONG, "green", "Long"),
            (SignalDirection.SHORT, "red", "Short"),
        ]:
            mask = [d is direction for d in directions]
            ts = [t for t, m in zip(timestamps, mask, strict=False) if m]
            if not ts:
                continue
            # Use y=0 if no price series to anchor dots.
            if price_series is not None:
                ys = []
                for t in ts:
                    try:
                        ys.append(float(price_series.asof(t)))
                    except (KeyError, TypeError):
                        ys.append(np.nan)
            else:
                ys = [0.0] * len(ts)
            ax.scatter(ts, ys, color=colour, label=label, s=20, zorder=5)

        ax.set_title("Signals")
        ax.legend(loc="best", fontsize="small")

    @staticmethod
    def _panel_equity(ax: plt.Axes, report: AnalysisReport) -> None:
        """Panel 4 -- Equity curve vs benchmark."""
        if report.backtest is None or report.backtest.equity_curve is None:
            _no_data(ax, "No backtest data")
            ax.set_title("Equity Curve")
            return

        eq = report.backtest.equity_curve
        ax.plot(eq.index, eq.values, color="steelblue", label="Strategy")

        # If a benchmark equity curve is available, overlay it.
        bench_eq = report.backtest.details.get("benchmark_equity_curve")
        if bench_eq is not None:
            ax.plot(bench_eq.index, bench_eq.values, color="grey", alpha=0.6, label="Benchmark")

        ax.set_title("Equity Curve")
        ax.set_ylabel("Portfolio Value")
        ax.legend(loc="best", fontsize="small")
