"""Does winter temperature in Chicago predict natural gas prices?

Natural gas demand spikes during cold winters (heating) and hot summers
(cooling). This example tests whether temperature deviations in Chicago
— a major population and energy hub — predict natural gas futures.

We use precipitation_sum as well to demonstrate multiple weather variables.
"""
from tradewind import PipelineBuilder, PipelineConfig

# Test temperature first
report = (
    PipelineBuilder()
    .with_weather("openmeteo", "Chicago", "temperature_2m_mean")
    .with_prices("yahoo", "natural-gas")
    .add_test("pearson")
    .add_test("granger")
    .add_test("lagged_xcorr")
    .add_validator("walk_forward")
    .add_validator("monte_carlo")
    .permutations(1000)  # fewer for speed
    .format("terminal")
    .run()
)

print(f"\nTemperature signal confidence: {report.overall_confidence.value}")
