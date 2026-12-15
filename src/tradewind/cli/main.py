"""Command-line interface for tradewind.

Usage::

    tradewind analyze coffee "São Paulo"
    tradewind analyze wheat "Kansas City" --weather-var precipitation_sum
    tradewind list-tests
    tradewind list-sources
"""

from __future__ import annotations

import sys
from datetime import date

import click

from tradewind._version import __version__


@click.group()
@click.version_option(version=__version__, prog_name="tradewind")
def cli() -> None:
    """Validate whether weather signals predict commodity prices."""


@cli.command()
@click.argument("commodity")
@click.argument("location")
@click.option(
    "--weather-var",
    default="temperature_2m_mean",
    show_default=True,
    help="Open-Meteo weather variable to test.",
)
@click.option("--start", type=click.DateTime(), default=None, help="Start date (YYYY-MM-DD).")
@click.option("--end", type=click.DateTime(), default=None, help="End date (YYYY-MM-DD).")
@click.option("--lag", type=int, default=30, show_default=True, help="Max lag in days to test.")
@click.option(
    "--permutations",
    type=int,
    default=10_000,
    show_default=True,
    help="Number of Monte Carlo permutations.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["terminal", "json", "csv"]),
    default="terminal",
    show_default=True,
    help="Output format.",
)
@click.option("--chart", type=click.Path(), default=None, help="Export chart to file.")
@click.option("--no-backtest", is_flag=True, help="Skip the backtest stage.")
@click.option(
    "--factor",
    multiple=True,
    help=(
        "Additional factor to include as a regressor (commodity name or "
        "Yahoo Finance ticker).  Can be repeated, e.g. "
        "--factor crude-oil --factor 'DX-Y.NYB'."
    ),
)
def analyze(
    commodity: str,
    location: str,
    weather_var: str,
    start: click.DateTime | None,
    end: click.DateTime | None,
    lag: int,
    permutations: int,
    output_format: str,
    chart: str | None,
    no_backtest: bool,
    factor: tuple[str, ...],
) -> None:
    """Analyze whether weather at LOCATION predicts COMMODITY prices."""
    from tradewind.config import PipelineConfig
    from tradewind.errors import TradewindError
    from tradewind.pipeline.runner import Pipeline

    reporters = [output_format]
    if chart:
        reporters.append("chart")

    config = PipelineConfig(
        start_date=start.date() if start else None,
        end_date=end.date() if end else None,
        max_lag=lag,
        n_permutations=permutations,
        run_backtest=not no_backtest,
        reporters=reporters,
    )

    # Each --factor value is a Yahoo Finance identifier (commodity name or
    # ticker symbol).  Convert to the dict format Pipeline.run() expects.
    factor_specs = [
        {"source": "yahoo", "identifier": f} for f in factor
    ] or None

    try:
        Pipeline().run(commodity, location, weather_var, config, factors=factor_specs)
    except TradewindError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)


@cli.command("list-tests")
def list_tests() -> None:
    """List all available statistical tests."""
    from tradewind.analysis import tests

    click.echo("Available statistical tests:")
    for name, test in sorted(tests.list_all().items()):
        desc = getattr(test, "description", "")
        click.echo(f"  {name:25s} {desc}")


@cli.command("list-sources")
def list_sources() -> None:
    """List all available data sources."""
    from tradewind.data import sources

    click.echo("Available data sources:")
    for name, source in sorted(sources.list_all().items()):
        click.echo(f"  {name}")


@cli.command("list-validators")
def list_validators() -> None:
    """List all available validation methods."""
    from tradewind.validation import validators

    click.echo("Available validators:")
    for name, validator in sorted(validators.list_all().items()):
        desc = getattr(validator, "description", "")
        click.echo(f"  {name:25s} {desc}")


@cli.command("list-signals")
def list_signals() -> None:
    """List all available signal generators."""
    from tradewind.signals import generators

    click.echo("Available signal generators:")
    for name, gen in sorted(generators.list_all().items()):
        desc = getattr(gen, "description", "")
        click.echo(f"  {name:25s} {desc}")
