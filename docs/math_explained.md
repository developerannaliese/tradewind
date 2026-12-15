# Statistical Tests and Validation Methods: Plain-English Guide

This document explains every statistical test and validation method in
tradewind without equations. For each one: what it measures, how it
works, when it matters for weather-commodity analysis, and what a good
result looks like.

---

## Statistical Tests

### 1. Pearson Correlation

**What it measures.**
The strength of the linear relationship between two variables.

**How it works.**
Pearson computes a single number (r) between -1 and +1. It asks: when
weather goes up, does price go up proportionally (positive r), down
proportionally (negative r), or neither (r near zero)? The calculation
centers both series around their means and measures how much they move
together relative to how much they move individually. The p-value tells
you how likely you would be to see an r this large if there were truly no
relationship.

**When it matters.**
Pearson is the natural first check for any weather-price link. Many
commodity relationships -- like temperature vs natural gas demand -- are
approximately linear over typical ranges. If the data is well-behaved
(no extreme outliers, roughly bell-shaped), Pearson is the most powerful
test available.

**What a good result looks like.**
An absolute r above 0.3 with a p-value below 0.01 is a strong starting
point. An r of 0.1 with p < 0.05 is statistically significant but
probably too weak to trade on. The sign tells you the direction:
negative r for "higher temperature, lower price" relationships.

---

### 2. Spearman Correlation

**What it measures.**
The strength of the monotonic (order-preserving) relationship between
two variables.

**How it works.**
Spearman replaces each value with its rank within its own series, then
computes a Pearson correlation on the ranks. This means extreme values
get compressed: whether a temperature reading is 40C or 50C, if both
are the highest in the dataset, they get the same rank. The result is
a correlation that captures any consistently increasing or decreasing
relationship, even if it is not a straight line.

**When it matters.**
Weather-commodity relationships are often monotonic but not linear.
Crop yields may decline sharply once temperature crosses a threshold,
creating a curve that Pearson underestimates. Spearman also resists
outliers -- a single day with a freak price spike will not distort
the result. Use it whenever you suspect the relationship is non-linear
or the data has heavy tails.

**What a good result looks like.**
Same interpretation as Pearson: absolute rho above 0.3 with p < 0.01.
If Spearman is notably stronger than Pearson, that is a clue the
relationship is non-linear -- worth investigating further with mutual
information or wavelet decomposition.

---

### 3. Lagged Cross-Correlation

**What it measures.**
The optimal delay between weather events and price movements.

**How it works.**
The test shifts the weather series forward by 0, 1, 2, ... up to
max_lag days and computes a Pearson correlation at each shift. The lag
with the highest absolute correlation is reported as the optimal lag.
At lag 14, for example, weather on day 1 is compared with price on day
15 -- testing whether weather predicts price 14 days later.

**When it matters.**
This is arguably the most important test for tradable signals. A drought
today does not move corn futures today -- it moves them once crop
reports, yield forecasts, and market sentiment propagate. Without lag
analysis, a genuinely predictive signal might show near-zero
contemporaneous correlation and be dismissed entirely. The optimal lag
also defines your trading window: a 14-day lag means you have 14 days to
position before the price moves.

**What a good result looks like.**
An optimal lag between 7 and 60 days with absolute r above 0.2 and
p < 0.01. A sharp, single-peak correlation profile is better than a
broad one -- it means there is one dominant delay, not vague persistence
across all lags.

---

### 4. Granger Causality

**What it measures.**
Whether past weather values help predict future prices beyond what past
prices alone can predict.

**How it works.**
Granger fits two models. The restricted model predicts today's price
using only past prices. The unrestricted model adds past weather values
as extra inputs. An F-test checks whether the extra weather terms
significantly improve the prediction. If they do, weather "Granger-
causes" price. The test scans multiple lag orders (1 day through
max_lag days) and reports the lag with the strongest evidence.

**When it matters.**
Correlation shows that weather and price move together; Granger
causality tests whether weather moves first and adds predictive
information. It is the standard econometric test for "does X predict Y?"
in time series analysis. Use it to confirm that the correlation you
found with the lag test actually represents a predictive relationship,
not just coincidental co-movement.

**What a good result looks like.**
A large F-statistic with p < 0.01 at a lag order that makes economic
sense (e.g., 7-30 days for agricultural commodities). Note: Granger
causality does not prove true causation -- it proves predictive
precedence.

---

### 5. Mutual Information

**What it measures.**
The total statistical dependence between weather and price, capturing
both linear and non-linear relationships.

**How it works.**
Mutual information discretizes both series into bins (like a 2D
histogram) and measures how much knowing the weather bin reduces
uncertainty about the price bin. If weather and price are independent,
knowing one tells you nothing about the other and MI is zero. If they
are perfectly related (in any way -- linear, curved, threshold-based),
MI is high. Significance is assessed by shuffling the weather series
1000 times and checking whether the real MI is unusually large compared
to the shuffled distribution.

**When it matters.**
Pearson and Spearman only capture monotonic relationships. But some
weather-commodity links are U-shaped or threshold-based: crop yields
are insensitive to temperature within the normal growing range but drop
sharply at both frost and heat extremes. MI detects these patterns
because it makes no assumptions about the shape of the relationship.

**What a good result looks like.**
MI well above zero with a permutation p-value below 0.01. The raw MI
value is in nats (a unit of information) and is hard to interpret in
isolation -- compare it to the permuted distribution instead. If the
observed MI is several standard deviations above the permuted mean,
the dependency is real.

---

### 6. Transfer Entropy

**What it measures.**
Directed, non-linear information flow from weather to price over time.

**How it works.**
Transfer entropy asks: how much does knowing yesterday's weather reduce
my uncertainty about today's price, after I already know yesterday's
price? It constructs three time-lagged variables (today's price,
yesterday's price, yesterday's weather), bins them, and measures how
much the weather variable adds. It is the non-linear, information-
theoretic analogue of Granger causality. Significance is assessed by
permutation testing.

**When it matters.**
Granger causality assumes linear relationships. Transfer entropy does
not. If you suspect that weather influences price through threshold
effects (e.g., soil moisture below a critical level causes crop
failure), transfer entropy will detect it even when Granger misses it.
It is the most sophisticated directional test in the toolkit.

**What a good result looks like.**
TE well above zero with permutation p < 0.05. Like MI, the raw value
is in nats. Compare to the permuted distribution: if the observed TE
is in the top 1% of shuffled values, the directional information flow
is real.

---

### 7. Linear Regression

**What it measures.**
How much price changes per unit change in weather, and what fraction of
price variance the weather variable explains.

**How it works.**
Fits a straight line: price = intercept + slope * weather. The slope
tells you the rate of change (e.g., each 1 degree C increase in
temperature raises natural gas price by $0.12/MMBtu). R-squared tells
you the fraction of price movement explained by weather (e.g., 0.15
means 15% of price variation is weather-driven). The F-test checks
whether the weather variable has any explanatory power at all.

**When it matters.**
Regression goes beyond correlation by quantifying the effect in
interpretable units. Knowing r = 0.6 is useful; knowing that each
degree of temperature change moves the price by a specific dollar
amount is actionable. Use it to estimate the economic magnitude of a
weather signal, not just its existence.

**What a good result looks like.**
A statistically significant F-test (p < 0.01), R-squared above 0.10,
and a slope whose magnitude and sign make economic sense. R-squared
above 0.30 is unusually strong for financial data.

---

### 8. Multiple Regression

**What it measures.**
The combined explanatory power of several weather variables acting
together.

**How it works.**
Fits a model with multiple weather inputs simultaneously: price =
intercept + b1 * temperature + b2 * rainfall + b3 * humidity + error.
Each coefficient measures that variable's independent contribution after
accounting for correlations between the weather variables themselves.
R-squared measures the total fraction of price variance explained by
the combination.

**When it matters.**
Commodity prices are rarely driven by a single weather factor. Corn
yields depend on temperature, rainfall, soil moisture, and growing-
degree days. Analyzing them one at a time causes omitted-variable bias:
you might attribute temperature's effect to rainfall because they are
correlated. Multiple regression teases them apart and measures their
combined impact honestly.

**What a good result looks like.**
A significant overall F-test with individual t-tests identifying which
variables contribute. Adjusted R-squared should be meaningfully higher
than any single-variable regression. Watch for multicollinearity: if
two predictors are highly correlated with each other, the individual
coefficients become unreliable even if the overall model is strong.

---

### 9. Spectral Analysis

**What it measures.**
Shared cyclical patterns between weather and price at specific
frequencies (timescales).

**How it works.**
Spectral analysis converts both time series from the time domain to the
frequency domain using the Fast Fourier Transform, then computes
coherence -- the frequency-domain analogue of correlation. A coherence
of 0.9 at a frequency corresponding to 365 days means weather and price
share a strong annual cycle. The analysis also identifies the dominant
period in each series individually. Significance is assessed by
shuffling the weather series and checking whether the coherence peak
is unusually high.

**When it matters.**
Many commodity-weather relationships are seasonal: winter heating demand
drives natural gas, monsoon rainfall drives rice, the growing season
drives corn. Time-domain correlations can miss these if the relationship
only exists at certain frequencies (the annual cycle) but is drowned by
noise at other frequencies (daily fluctuations). Spectral analysis
isolates each frequency band and asks whether weather and price are
related specifically at that timescale.

**What a good result looks like.**
High coherence (above 0.5) at a frequency that corresponds to a known
seasonal pattern, with a permutation p-value below 0.05. If the dominant
weather period (e.g., 365 days) matches a coherence peak, the seasonal
connection is confirmed.

---

### 10. Wavelet Decomposition

**What it measures.**
The specific timescale (daily, weekly, monthly, seasonal) at which
weather and price are most strongly correlated.

**How it works.**
Wavelet decomposition breaks both series into layers: daily
fluctuations, weekly patterns, monthly trends, seasonal cycles, and
long-term drift. It then computes the correlation between weather and
price at each layer separately. Level 1 captures 2-day noise, level 5
captures roughly 32-day trends, level 7 captures quarterly patterns.
The level with the highest correlation tells you the timescale that
matters most.

**When it matters.**
Maybe daily temperature noise does not predict daily coffee prices, but
the 30-day temperature trend does. Wavelet decomposition answers the
question that neither correlation nor spectral analysis answers
directly: at which timescale is the relationship strongest? This is
directly actionable for choosing your forecast horizon and trading
frequency.

**What a good result looks like.**
A clear peak in correlation at one timescale with p < 0.05, while other
timescales show weak or no correlation. For example, strong correlation
at level 5 (roughly 32-day trends) with weak correlation at levels 1-3
(daily to weekly noise) means monthly weather forecasts are the right
input for trading decisions.

---

## Validation Methods

### 1. Walk-Forward Validation

**What it proves.**
The signal persists across multiple non-overlapping time periods and is
not overfit to one era.

**How it works.**
Splits the data into 5 (default) expanding windows. For each window,
runs the statistical test on that subset alone. If the signal only shows
up in one or two windows (say, 2015-2017) but vanishes in the others,
it was probably a coincidence or a regime that no longer exists. The
signal is considered robust only when at least half of the out-of-sample
windows are individually significant.

**When it matters.**
A test might show p < 0.001 on the full 10-year dataset, but if that
significance comes entirely from one unusual year (a drought, a frost
event), the signal is not reliable for future trading. Walk-forward
testing is the standard defense against overfitting in quantitative
finance.

**What a good result looks like.**
At least 3 out of 5 windows (or more) showing significance at p < 0.05.
Ideally the test statistics are of similar magnitude across windows --
that indicates a stable, persistent effect rather than one driven by a
single extreme event.

---

### 2. Monte Carlo Permutation Testing

**What it proves.**
The signal is stronger than what random chance produces, even after
accounting for the temporal structure (autocorrelation) of the data.

**How it works.**
Shuffles the weather data 10,000 times using block permutation --
contiguous blocks of data are rearranged, preserving the internal
autocorrelation structure that naive shuffling destroys. For each
shuffle, the statistical test is re-run. The permutation p-value is the
fraction of shuffled test statistics that equal or exceed the real one.
Block size is set to the square root of the sample size, which balances
autocorrelation preservation against permutation diversity.

**When it matters.**
Standard p-values assume independent observations, but weather and price
data are autocorrelated (today's temperature is similar to yesterday's).
This violates the independence assumption and can produce artificially
small p-values. Monte Carlo permutation with block shuffling gives you a
p-value that respects the temporal structure of the data. If the signal
still ranks in the top 1% under these conditions, it is genuine.

**What a good result looks like.**
A permutation rank below 0.01 (the real signal is in the top 1% of the
shuffled distribution). The closer to zero, the less likely the result
is due to chance.

---

### 3. Multiple Testing Correction

**What it proves.**
The signal survives correction for the fact that you tested many
hypotheses simultaneously.

**How it works.**
When tradewind runs 10 statistical tests, some will appear significant
by pure chance (at p < 0.05, you expect about 1 in 20 to be a false
positive). Multiple testing correction adjusts the p-values upward to
account for this. Bonferroni correction divides the significance
threshold by the number of tests (conservative but simple). Benjamini-
Hochberg FDR correction is less conservative, controlling the expected
proportion of false discoveries rather than the probability of any false
discovery.

**When it matters.**
Always, unless you are running a single test. If you test 10 weather-
price pairs and declare any p < 0.05 result significant, you are almost
guaranteed to find something by accident. Multiple testing correction is
the guardrail that prevents you from fooling yourself with data mining.

**What a good result looks like.**
The Bonferroni-corrected p-value is still below 0.05. If Bonferroni
kills the significance but BH FDR preserves it, the result is marginal
-- worth investigating but not conclusive. If both methods reject the
null, the signal is robust to multiple testing.

---

### 4. Signal Decay Detection

**What it proves.**
The signal has not weakened over time -- the edge has not been
arbitraged away by other market participants.

**How it works.**
Splits the data into overlapping rolling windows, runs the statistical
test on each, and fits a linear trend to the absolute test statistic
over time. If the slope is significantly negative (the signal is getting
weaker as you move forward in time), the signal is decaying. The
detector also estimates the half-life: how many observations until the
signal strength drops by half.

**When it matters.**
Markets adapt. A weather signal that was profitable in 2010 may have
been discovered and exploited by enough traders that the edge is gone by
2025. Signal decay detection catches this. A strong but decaying signal
is worse than a moderate but stable one, because the decay will continue
into the future.

**What a good result looks like.**
A flat or upward-sloping trend (no decay). If the slope is negative
but the slope p-value is above 0.1, the apparent decline is not
statistically significant and the signal is considered stable. A
significantly negative slope with a short estimated half-life is a
warning: the signal existed but is disappearing.
