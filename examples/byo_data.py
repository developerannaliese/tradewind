"""Bring your own data: plug custom DataFrames into tradewind.

You don't need to use the built-in data sources. This example shows
how to analyze any two time series — your proprietary weather data,
alternative price feeds, or completely different datasets.
"""
import numpy as np
import pandas as pd

from tradewind import Pipeline, PipelineConfig

# Generate synthetic data for demonstration.
# In practice, load your CSVs or database exports here.
rng = np.random.default_rng(42)
dates = pd.date_range("2018-01-01", periods=1500, freq="D")

# Synthetic weather with a seasonal pattern
weather = 20 + 10 * np.sin(2 * np.pi * np.arange(1500) / 365) + rng.normal(0, 3, 1500)
weather_df = pd.DataFrame({"temperature": weather}, index=dates)

# Synthetic price with a lagged weather relationship + noise
price = 100 + np.cumsum(0.02 * np.roll(weather - 20, 7) + rng.normal(0, 1, 1500))
price_df = pd.DataFrame({"close": price}, index=dates)

# Run the pipeline with custom data
config = PipelineConfig(
    n_permutations=500,  # fewer for speed in this demo
    reporters=["terminal"],
)

pipeline = Pipeline()
report = pipeline.run_from_dataframes(
    weather_df=weather_df,
    price_df=price_df,
    weather_column="temperature",
    price_column="close",
    config=config,
)

print(f"\nOverall confidence: {report.overall_confidence.value}")
print(f"Best test: {report.test_results[0].test_name} (p={report.test_results[0].p_value:.4f})")
