"""Rich terminal reporter -- the flagship output for tradewind.

Prints a fully-formatted analysis report to the terminal using the Rich
library.  The output is structured as a series of panels and tables:

1. Header panel with commodity, location, weather variable, date range, and
   observation count.
2. Statistical Tests table (test name, statistic, p-value, confidence, lag).
3. Validation Results table (method, robust?, corrected p-value, details).
4. Signal Summary (count and direction breakdown).
5. Backtest Performance table (total return, Sharpe, drawdown, win rate,
   trade count -- each compared against the benchmark).
6. Overall Verdict panel coloured by aggregate confidence.
"""
from __future__ import annotations

import logging
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tradewind.types import (
    AnalysisReport,
    BacktestResult,
    Confidence,
    SignalDirection,
)

logger = logging.getLogger(__name__)

_CONFIDENCE_STYLES: dict[Confidence, str] = {
    Confidence.HIGH: "bold green",
    Confidence.MODERATE: "yellow",
    Confidence.LOW: "red",
    Confidence.NONE: "dim",
}


def _confidence_text(confidence: Confidence) -> Text:
    """Return a Rich Text object coloured by confidence level."""
    style = _CONFIDENCE_STYLES.get(confidence, "dim")
    return Text(confidence.value.upper(), style=style)


def _fmt(value: float | None, precision: int = 4) -> str:
    """Format a float for display, returning '--' when *None*."""
    if value is None:
        return "--"
    return f"{value:.{precision}f}"


class TerminalReporter:
    """Render an :class:`AnalysisReport` as rich terminal output.

    The reporter writes directly to *stdout* via a :class:`rich.console.Console`
    and returns ``None``.  Every section is defensive: if a list is empty or
    the backtest is absent, the section is silently skipped rather than
    crashing.
    """

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console()

    @property
    def name(self) -> str:  # noqa: D401
        """Reporter identifier."""
        return "terminal"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self, report: AnalysisReport, **kwargs: Any) -> None:
        """Print the full analysis report to the terminal.

        Parameters
        ----------
        report:
            A populated :class:`AnalysisReport`.
        **kwargs:
            Unused; accepted for protocol compatibility.

        Returns
        -------
        None
            Output goes to *stdout*.
        """
        logger.info("Rendering terminal report for %s", report.commodity)

        self._render_header(report)
        self._render_test_results(report)
        self._render_validation_results(report)
        self._render_signal_summary(report)
        self._render_backtest(report)
        self._render_verdict(report)

        return None

    # ------------------------------------------------------------------
    # Private section renderers
    # ------------------------------------------------------------------

    def _render_header(self, report: AnalysisReport) -> None:
        start, end = report.date_range
        body = (
            f"[bold]Commodity:[/bold]        {report.commodity}\n"
            f"[bold]Location:[/bold]         {report.weather_location}\n"
            f"[bold]Weather Variable:[/bold] {report.weather_variable}\n"
            f"[bold]Date Range:[/bold]       {start} to {end}\n"
            f"[bold]Observations:[/bold]     {report.n_observations:,}"
        )
        self._console.print(Panel(body, title="Tradewind Analysis", expand=False))

    def _render_test_results(self, report: AnalysisReport) -> None:
        if not report.test_results:
            return

        table = Table(title="Statistical Tests")
        table.add_column("Test", style="cyan")
        table.add_column("Statistic", justify="right")
        table.add_column("p-value", justify="right")
        table.add_column("Confidence")
        table.add_column("Lag", justify="right")

        for tr in report.test_results:
            table.add_row(
                tr.test_name,
                _fmt(tr.statistic),
                _fmt(tr.p_value),
                _confidence_text(tr.confidence),
                str(tr.optimal_lag) if tr.optimal_lag is not None else "--",
            )

        self._console.print(table)

    def _render_validation_results(self, report: AnalysisReport) -> None:
        if not report.validation_results:
            return

        table = Table(title="Validation Results")
        table.add_column("Method", style="cyan")
        table.add_column("Robust?")
        table.add_column("Corrected p-value", justify="right")
        table.add_column("Details")

        for vr in report.validation_results:
            robust_marker = (
                Text("\u2714", style="green") if vr.is_robust
                else Text("\u2718", style="red")
            )
            corrected = (
                _fmt(vr.corrected_p_value)
                if vr.corrected_p_value is not None else "--"
            )
            details_str = (
                ", ".join(f"{k}={v}" for k, v in vr.details.items())
                if vr.details else "--"
            )
            table.add_row(vr.method, robust_marker, corrected, details_str)

        self._console.print(table)

    def _render_signal_summary(self, report: AnalysisReport) -> None:
        if not report.signals:
            return

        n_long = sum(1 for s in report.signals if s.direction is SignalDirection.LONG)
        n_short = sum(1 for s in report.signals if s.direction is SignalDirection.SHORT)
        n_flat = sum(1 for s in report.signals if s.direction is SignalDirection.FLAT)

        body = (
            f"[bold]Total Signals:[/bold] {len(report.signals)}\n"
            f"  [green]{n_long} long[/green]  |  "
            f"[red]{n_short} short[/red]  |  "
            f"[dim]{n_flat} flat[/dim]"
        )
        self._console.print(Panel(body, title="Signal Summary", expand=False))

    def _render_backtest(self, report: AnalysisReport) -> None:
        bt: BacktestResult | None = report.backtest
        if bt is None:
            return

        table = Table(title="Backtest Performance")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")
        table.add_column("Benchmark", justify="right")

        rows: list[tuple[str, float, float | None, bool]] = [
            ("Total Return", bt.total_return, bt.benchmark_return, True),
            ("Sharpe Ratio", bt.sharpe_ratio, None, True),
            ("Max Drawdown", bt.max_drawdown, None, False),
            ("Win Rate", bt.win_rate, None, True),
            ("N Trades", bt.n_trades, None, None),  # type: ignore[arg-type]
        ]

        for label, value, benchmark, higher_is_better in rows:
            val_str = _fmt(value) if isinstance(value, float) else str(value)
            bench_str = _fmt(benchmark) if benchmark is not None else "--"

            if benchmark is not None and higher_is_better is not None:
                beats = (
                    (higher_is_better and value > benchmark)
                    or (not higher_is_better and value < benchmark)
                )
                style = "green" if beats else "red"
                val_text = Text(val_str, style=style)
            else:
                val_text = Text(val_str)

            table.add_row(label, val_text, bench_str)

        self._console.print(table)

    def _render_verdict(self, report: AnalysisReport) -> None:
        style = _CONFIDENCE_STYLES.get(report.overall_confidence, "dim")
        confidence_label = Text(report.overall_confidence.value.upper(), style=style)

        body = Text.assemble(
            ("Overall Confidence: ", "bold"),
            confidence_label,
            "\n\n",
            report.summary or "No summary available.",
        )
        self._console.print(
            Panel(body, title="Verdict", border_style=style, expand=False)
        )
