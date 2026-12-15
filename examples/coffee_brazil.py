"""Does weather in São Paulo predict coffee prices?

Coffee is one of the most weather-sensitive commodities. Brazil produces
~35% of the world's coffee, and frost or drought in the growing regions
can devastate crops and spike prices.

This example runs the full tradewind pipeline to test whether temperature
in São Paulo has historically predicted coffee futures prices.
"""
from tradewind import validate

report = validate("coffee", "São Paulo")

# The terminal reporter prints results automatically.
# To inspect programmatically:
print(f"\nOverall confidence: {report.overall_confidence.value}")
print(f"Number of tests run: {len(report.test_results)}")
print(f"Robust validations: {sum(1 for v in report.validation_results if v.is_robust)}")
if report.backtest:
    print(f"Backtest return: {report.backtest.total_return:.2%}")
    print(f"Buy-and-hold return: {report.backtest.benchmark_return:.2%}")
