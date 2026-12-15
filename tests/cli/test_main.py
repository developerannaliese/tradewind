"""Tests for the tradewind CLI commands using click.testing.CliRunner."""

from click.testing import CliRunner

from tradewind.cli.main import cli


def test_cli_version():
    """--version prints the current version string."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_cli_list_tests():
    """list-tests includes pearson in the output."""
    runner = CliRunner()
    result = runner.invoke(cli, ["list-tests"])
    assert result.exit_code == 0
    assert "pearson" in result.output


def test_cli_list_sources():
    """list-sources includes openmeteo in the output."""
    runner = CliRunner()
    result = runner.invoke(cli, ["list-sources"])
    assert result.exit_code == 0
    assert "openmeteo" in result.output


def test_cli_list_validators():
    """list-validators includes walk_forward in the output."""
    runner = CliRunner()
    result = runner.invoke(cli, ["list-validators"])
    assert result.exit_code == 0
    assert "walk_forward" in result.output


def test_cli_list_signals():
    """list-signals includes zscore in the output."""
    runner = CliRunner()
    result = runner.invoke(cli, ["list-signals"])
    assert result.exit_code == 0
    assert "zscore" in result.output
