"""FFT spectral analysis for weather-price relationships.

This module uses frequency-domain methods to detect *cyclical* patterns that
weather and price series share.  While correlation tests measure relationship
strength in the time domain, spectral analysis asks: **at which frequencies
(cycles per day) are the two series most coherent?**

The key concept is **coherence** -- the frequency-domain analogue of
correlation.  If weather has a strong 90-day cycle and price does too, the
coherence at the 90-day frequency will be high, even if the two series look
unrelated on a day-to-day basis.

Provides:

1. **SpectralAnalysis** -- measures frequency-domain coherence between weather
   and price, identifies dominant periods in each series, and estimates
   statistical significance via permutation testing.

Satisfies the :class:`~tradewind.analysis.protocols.StatisticalTest` protocol
and produces :class:`~tradewind.types.TestResult` instances.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq

from tradewind.errors import InsufficientDataError, TestError
from tradewind.types import AlignedPair, TestResult, p_value_to_confidence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Spectral coherence analysis
# ---------------------------------------------------------------------------


class SpectralAnalysis:
    """FFT-based spectral coherence between weather and price series.

    Math
    ----
    **Coherence** at frequency f is defined as:

        C_xy(f) = |P_xy(f)|^2 / (P_xx(f) * P_yy(f))

    where P_xy is the cross-spectral density and P_xx, P_yy are the
    auto-spectral densities.  Coherence ranges from 0 (no linear relationship
    at frequency f) to 1 (perfectly correlated at frequency f).

    This is computed using Welch's method via ``scipy.signal.coherence``,
    which splits the data into overlapping segments, windows each segment,
    computes periodograms, and averages them to reduce variance.

    **Dominant periods** are found by computing the FFT (``scipy.fft.rfft``)
    of each series individually and identifying the frequency with the
    largest magnitude (excluding the DC component at frequency 0).

    **Statistical significance** is estimated via a permutation approach:

    1. Shuffle the weather series 500 times (breaking the temporal
       relationship while preserving the marginal distribution).
    2. For each shuffle, compute the maximum coherence across all frequencies.
    3. The p-value is the fraction of permuted max-coherences that exceed or
       equal the observed max coherence.

    This non-parametric approach avoids distributional assumptions about the
    null coherence distribution.

    Interpretation
    --------------
    * **Max coherence** near 1.0 at a specific frequency means that weather
      and price share a strong cyclical pattern at that timescale.

    * **Dominant periods**: if weather has a dominant period of 365 days
      (annual cycle) and price has a dominant period of 90 days (quarterly),
      the coherence at 365 days may still be high if both series have
      *some* energy at that frequency, even if it is not the strongest peak
      in the price spectrum.

    * **Optimal lag** (period of max coherence): converting the frequency of
      maximum coherence to a period (1 / frequency) gives the timescale at
      which the two series are most synchronized.  This is NOT a lag in the
      time-domain sense but rather the cycle length of the shared oscillation.

    Why this test
    -------------
    Many commodity-weather relationships are seasonal: winter heating demand
    drives natural gas, monsoon rainfall drives rice prices, the growing
    season drives corn.  Time-domain correlations can miss these if the
    relationship only exists at certain frequencies (e.g. the annual cycle)
    but is overwhelmed by noise at other frequencies.  Spectral analysis
    isolates each frequency band and asks whether weather and price are
    related *specifically at that timescale*, making it a powerful complement
    to time-domain tests.
    """

    #: Number of permutations for significance estimation.
    N_PERMUTATIONS: int = 500

    @property
    def name(self) -> str:
        return "spectral_analysis"

    @property
    def description(self) -> str:
        return (
            "FFT spectral coherence analysis finding cyclical patterns "
            "shared between weather and price series."
        )

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Compute spectral coherence and dominant periods.

        Parameters
        ----------
        pair : AlignedPair
            Aligned weather and price data at daily frequency (fs=1.0).
        **kwargs
            n_permutations : int
                Number of permutations for the significance test
                (default 500).

        Returns
        -------
        TestResult where:
            statistic   = maximum coherence value across all frequencies
            p_value     = permutation-based p-value
            effect_size = max coherence (same as statistic; coherence is
                          already a [0, 1] measure of association strength)
            optimal_lag = period in days corresponding to the frequency of
                          maximum coherence (int(round(1 / freq)))
            details     = {
                "frequencies":             list[float],
                "coherence":               list[float],
                "dominant_weather_period":  float  (days),
                "dominant_price_period":    float  (days),
                "max_coherence_frequency":  float,
                "n_permutations":           int,
            }

        Raises
        ------
        InsufficientDataError
            If fewer than 256 observations are available.
        TestError
            If the coherence computation fails.
        """
        n = pair.n_observations
        if n < self.minimum_observations():
            raise InsufficientDataError(
                f"SpectralAnalysis requires at least {self.minimum_observations()} "
                f"observations, got {n}."
            )

        n_perms = int(kwargs.get("n_permutations", self.N_PERMUTATIONS))

        weather = pair.weather.series.values.astype(float)
        price = pair.price.series.values.astype(float)

        logger.info(
            "Running spectral coherence: %s vs %s  (n=%d, permutations=%d)",
            pair.weather.name,
            pair.price.name,
            n,
            n_perms,
        )

        # ----- Coherence via Welch's method (daily sampling, fs=1.0) -----
        try:
            freqs, coh = signal.coherence(weather, price, fs=1.0)
        except Exception as exc:
            raise TestError(
                f"Coherence computation failed: {exc}"
            ) from exc

        # Exclude the DC component (frequency = 0).
        if len(freqs) > 1 and freqs[0] == 0.0:
            freqs = freqs[1:]
            coh = coh[1:]

        if len(coh) == 0:
            raise TestError(
                "Coherence computation returned no usable frequency bins."
            )

        max_idx = int(np.argmax(coh))
        max_coherence = float(coh[max_idx])
        max_freq = float(freqs[max_idx])

        # Convert frequency to period in days.
        optimal_period = int(round(1.0 / max_freq)) if max_freq > 0 else n

        # ----- Dominant periods from individual FFTs -----
        dominant_weather_period = self._dominant_period(weather)
        dominant_price_period = self._dominant_period(price)

        # ----- Permutation test for significance -----
        rng = np.random.default_rng(seed=42)
        perm_max_coherences = np.empty(n_perms)

        for i in range(n_perms):
            shuffled = rng.permutation(weather)
            try:
                _, perm_coh = signal.coherence(shuffled, price, fs=1.0)
            except Exception:
                perm_max_coherences[i] = 0.0
                continue

            # Exclude DC component.
            if len(perm_coh) > 1:
                perm_coh = perm_coh[1:]
            perm_max_coherences[i] = float(np.max(perm_coh)) if len(perm_coh) > 0 else 0.0

        # p-value: fraction of permuted max coherences >= observed.
        p_value = float(np.mean(perm_max_coherences >= max_coherence))

        logger.info(
            "SpectralAnalysis result: max_coherence=%.4f at freq=%.6f "
            "(period=%d days), p=%.6f",
            max_coherence,
            max_freq,
            optimal_period,
            p_value,
        )

        return TestResult(
            test_name=self.name,
            statistic=max_coherence,
            p_value=p_value,
            confidence=p_value_to_confidence(p_value, effect_size=max_coherence),
            effect_size=max_coherence,
            optimal_lag=optimal_period,
            details={
                "frequencies": [float(f) for f in freqs],
                "coherence": [float(c) for c in coh],
                "dominant_weather_period": dominant_weather_period,
                "dominant_price_period": dominant_price_period,
                "max_coherence_frequency": max_freq,
                "n_permutations": n_perms,
            },
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """FFT-based methods need a reasonable number of data points to
        resolve meaningful frequency components.  256 observations (roughly
        8-9 months of daily data) is the minimum for a useful spectral
        decomposition."""
        return 256

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dominant_period(values: np.ndarray) -> float:
        """Find the dominant period (in days) of a time series via FFT.

        Computes the real FFT, identifies the frequency with the largest
        magnitude (excluding DC), and returns 1/frequency.

        Parameters
        ----------
        values : np.ndarray
            1-D array of daily observations.

        Returns
        -------
        float
            The dominant period in days.
        """
        n = len(values)
        fft_vals = rfft(values)
        fft_freqs = rfftfreq(n, d=1.0)  # d=1.0 for daily sampling

        # Exclude DC (index 0).
        magnitudes = np.abs(fft_vals[1:])
        freqs = fft_freqs[1:]

        if len(magnitudes) == 0:
            return float(n)

        peak_idx = int(np.argmax(magnitudes))
        peak_freq = float(freqs[peak_idx])

        if peak_freq == 0.0:
            return float(n)

        return float(1.0 / peak_freq)
