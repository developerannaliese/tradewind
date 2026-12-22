"""Mutual information and transfer entropy for weather-price relationships.

These information-theoretic tests complement the linear methods (correlation,
Granger causality) by capturing *any* statistical dependency between two
variables, including non-linear, threshold, and interaction effects that
linear models miss entirely.

Background
----------
**Mutual information (MI)** measures the reduction in uncertainty about one
variable given knowledge of the other:

    MI(X; Y) = H(X) + H(Y) - H(X, Y)

where H denotes Shannon entropy.  MI is zero if and only if X and Y are
statistically independent, and is always non-negative.  Unlike Pearson
correlation (which is bounded to [-1, 1] and only captures linear
association), MI captures the full dependence structure.

**Transfer entropy (TE)** extends MI to measure *directed* information flow
across time:

    TE(X -> Y) = H(Y_t | Y_{t-1}) - H(Y_t | Y_{t-1}, X_{t-1})

This quantifies how much knowing past X reduces uncertainty about future Y,
*beyond* what past Y already tells us.  Unlike Granger causality (which
assumes linearity), TE captures non-linear directional information flow.

Both estimators use binned histograms to avoid a heavy dependency on
sklearn or specialized MI libraries.
"""
from __future__ import annotations

import logging

import numpy as np

from tradewind.types import AlignedPair, Confidence, TestResult, p_value_to_confidence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared binning helpers
# ---------------------------------------------------------------------------


def _equal_frequency_bins(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Discretize *x* into *n_bins* equal-frequency (quantile) bins.

    Equal-frequency binning ensures that every bin has roughly the same
    number of observations, which is more robust than equal-width binning
    when the data is skewed or heavy-tailed (common for commodity prices).

    Parameters
    ----------
    x:
        1-D numeric array.
    n_bins:
        Number of bins.

    Returns
    -------
    np.ndarray
        Integer bin labels in ``[0, n_bins)``.
    """
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(x, quantiles)
    # np.searchsorted assigns each value to its bin.
    # Clip to [0, n_bins - 1] in case of edge rounding.
    bins = np.searchsorted(edges[1:-1], x, side="right")
    return bins.astype(int)


def _joint_histogram(
    bx: np.ndarray,
    by: np.ndarray,
    n_bins_x: int,
    n_bins_y: int,
) -> np.ndarray:
    """Compute a 2-D joint histogram from bin-label arrays.

    Parameters
    ----------
    bx, by:
        Integer bin labels (same length).
    n_bins_x, n_bins_y:
        Number of bins in each dimension.

    Returns
    -------
    np.ndarray
        Shape ``(n_bins_x, n_bins_y)`` count array.
    """
    hist = np.zeros((n_bins_x, n_bins_y), dtype=float)
    np.add.at(hist, (bx, by), 1.0)
    return hist


def _joint_histogram_3d(
    bx: np.ndarray,
    by: np.ndarray,
    bz: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """Compute a 3-D joint histogram from bin-label arrays.

    Parameters
    ----------
    bx, by, bz:
        Integer bin labels (same length).
    n_bins:
        Number of bins in each dimension (assumed equal).

    Returns
    -------
    np.ndarray
        Shape ``(n_bins, n_bins, n_bins)`` count array.
    """
    hist = np.zeros((n_bins, n_bins, n_bins), dtype=float)
    np.add.at(hist, (bx, by, bz), 1.0)
    return hist


def _mi_from_bins(
    bx: np.ndarray,
    by: np.ndarray,
    n_bins: int,
) -> float:
    """Compute mutual information from pre-binned arrays.

    Uses the plug-in (maximum-likelihood) estimator:

        MI = sum_{x,y} p(x,y) * log( p(x,y) / (p(x)*p(y)) )

    where probabilities are estimated from the joint and marginal bin
    counts.  The logarithm is natural (base e), so MI is in nats.

    Parameters
    ----------
    bx, by:
        Integer bin labels.
    n_bins:
        Number of bins (same for both dimensions).

    Returns
    -------
    float
        Mutual information in nats (non-negative).
    """
    n = len(bx)
    joint = _joint_histogram(bx, by, n_bins, n_bins)
    p_joint = joint / n

    # Marginals from the joint to stay numerically consistent.
    p_x = p_joint.sum(axis=1)
    p_y = p_joint.sum(axis=0)

    mi = 0.0
    for i in range(n_bins):
        for j in range(n_bins):
            if p_joint[i, j] > 0 and p_x[i] > 0 and p_y[j] > 0:
                mi += p_joint[i, j] * np.log(p_joint[i, j] / (p_x[i] * p_y[j]))

    # MI should be non-negative; clamp numerical noise.
    return max(mi, 0.0)


def _conditional_entropy_yz_given_z(
    by: np.ndarray,
    bz: np.ndarray,
    n_bins: int,
) -> float:
    """Compute H(Y | Z) from binned arrays.

    H(Y | Z) = H(Y, Z) - H(Z)

    Parameters
    ----------
    by, bz:
        Integer bin labels.
    n_bins:
        Number of bins.

    Returns
    -------
    float
        Conditional entropy in nats.
    """
    n = len(by)
    joint_yz = _joint_histogram(by, bz, n_bins, n_bins)
    p_yz = joint_yz / n
    p_z = p_yz.sum(axis=0)

    h_yz = 0.0
    for i in range(n_bins):
        for j in range(n_bins):
            if p_yz[i, j] > 0:
                h_yz -= p_yz[i, j] * np.log(p_yz[i, j])

    h_z = 0.0
    for j in range(n_bins):
        if p_z[j] > 0:
            h_z -= p_z[j] * np.log(p_z[j])

    return h_yz - h_z


def _conditional_entropy_y_given_wz(
    by: np.ndarray,
    bw: np.ndarray,
    bz: np.ndarray,
    n_bins: int,
) -> float:
    """Compute H(Y | W, Z) from binned arrays.

    H(Y | W, Z) = H(Y, W, Z) - H(W, Z)

    Parameters
    ----------
    by:
        Bin labels for Y.
    bw:
        Bin labels for W.
    bz:
        Bin labels for Z.
    n_bins:
        Number of bins per dimension.

    Returns
    -------
    float
        Conditional entropy in nats.
    """
    n = len(by)
    # 3-D joint histogram: (Y, W, Z)
    joint_ywz = _joint_histogram_3d(by, bw, bz, n_bins)
    p_ywz = joint_ywz / n

    # Marginal over Y -> (W, Z)
    p_wz = p_ywz.sum(axis=0)

    h_ywz = 0.0
    for i in range(n_bins):
        for j in range(n_bins):
            for k in range(n_bins):
                if p_ywz[i, j, k] > 0:
                    h_ywz -= p_ywz[i, j, k] * np.log(p_ywz[i, j, k])

    h_wz = 0.0
    for j in range(n_bins):
        for k in range(n_bins):
            if p_wz[j, k] > 0:
                h_wz -= p_wz[j, k] * np.log(p_wz[j, k])

    return h_ywz - h_wz


# ---------------------------------------------------------------------------
# MutualInformation
# ---------------------------------------------------------------------------


class MutualInformation:
    """Mutual information between weather and price series.

    Mutual information (MI) measures the total statistical dependence
    between two random variables.  It is defined as:

        MI(X; Y) = sum_{x,y} p(x,y) * log( p(x,y) / (p(x)*p(y)) )

    MI is zero if and only if X and Y are independent, and is always
    non-negative.  Unlike Pearson correlation, it captures *any* form of
    statistical association -- including non-linear, U-shaped, and
    threshold relationships that are common in weather-commodity links
    (e.g., crop yields drop sharply below a frost threshold but are
    insensitive to temperature variation within the growing range).

    The estimator discretizes both series into equal-frequency bins and
    computes the plug-in MI estimate.  The natural logarithm is used, so
    the result is in **nats** (1 nat = 1/ln(2) bits ~ 1.443 bits).

    Statistical significance is assessed via a permutation test: the
    weather series is shuffled 1000 times and MI is recomputed each time.
    The p-value is the fraction of permuted MI values that meet or exceed
    the observed MI.

    Parameters
    ----------
    n_bins : int
        Number of equal-frequency bins for discretization.  Passed via
        ``**kwargs`` to :meth:`run`; defaults to 20.
    n_permutations : int
        Number of permutation shuffles for the significance test.  Passed
        via ``**kwargs``; defaults to 1000.
    """

    @property
    def name(self) -> str:
        """Short identifier for this test."""
        return "mutual_information"

    @property
    def description(self) -> str:
        """One-line description of what this test measures."""
        return (
            "Measures total statistical dependence (linear and non-linear) "
            "between weather and price series using binned mutual information."
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """Minimum data points needed for reliable binning.

        With 20 bins and a 2-D histogram (20x20 = 400 cells), we need
        substantially more than 400 points.  100 is a practical lower
        bound that gives roughly 5 observations per bin on average.

        Returns
        -------
        int
            100.
        """
        return 100

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Compute mutual information and assess significance.

        Parameters
        ----------
        pair:
            Aligned weather and price series.
        **kwargs:
            ``n_bins`` (int, default 20): number of quantile bins.
            ``n_permutations`` (int, default 1000): permutation count.

        Returns
        -------
        TestResult
            ``statistic`` is the MI value in nats, ``effect_size`` is
            also the MI value, and ``p_value`` comes from the permutation
            test.
        """
        n_bins_requested: int = int(kwargs.get("n_bins", 20))  # type: ignore[arg-type]
        n_permutations: int = int(kwargs.get("n_permutations", 1000))  # type: ignore[arg-type]

        weather = pair.weather.series.values.astype(float)
        price = pair.price.series.values.astype(float)

        n_obs = len(weather)
        min_obs = self.minimum_observations()
        if n_obs < min_obs:
            logger.warning(
                "Mutual information requires at least %d observations, got %d",
                min_obs,
                n_obs,
            )
            return TestResult(
                test_name=self.name,
                statistic=0.0,
                p_value=1.0,
                confidence=Confidence.NONE,
                effect_size=0.0,
                optimal_lag=None,
                details={"error": f"Insufficient observations: {n_obs} < {min_obs}"},
            )

        # Adaptive bin count: cap so that we average at least 5 observations
        # per cell in the 2-D histogram (n_bins^2 cells).
        n_bins = min(n_bins_requested, max(2, int(np.sqrt(n_obs / 5))))

        # Discretize into equal-frequency bins.
        bw = _equal_frequency_bins(weather, n_bins)
        bp = _equal_frequency_bins(price, n_bins)

        # Observed MI.
        mi_observed = _mi_from_bins(bw, bp, n_bins)

        # Permutation test: shuffle weather, recompute MI.
        rng = np.random.default_rng(seed=42)
        mi_permuted = np.empty(n_permutations, dtype=float)
        for i in range(n_permutations):
            bw_shuffled = rng.permutation(bw)
            mi_permuted[i] = _mi_from_bins(bw_shuffled, bp, n_bins)

        # p-value: fraction of permuted MI >= observed MI.
        p_value = float(np.mean(mi_permuted >= mi_observed))

        logger.info(
            "Mutual information: MI=%.6f nats, p=%.4f (permutation test, n=%d)",
            mi_observed,
            p_value,
            n_permutations,
        )

        confidence = p_value_to_confidence(p_value, effect_size=mi_observed)

        return TestResult(
            test_name=self.name,
            statistic=mi_observed,
            p_value=p_value,
            confidence=confidence,
            effect_size=mi_observed,
            optimal_lag=None,
            details={
                "n_bins": n_bins,
                "n_permutations": n_permutations,
                "mi_nats": mi_observed,
                "permuted_mi_mean": float(np.mean(mi_permuted)),
                "permuted_mi_std": float(np.std(mi_permuted)),
                "permuted_mi_max": float(np.max(mi_permuted)),
                "unit": "nats",
            },
        )


# ---------------------------------------------------------------------------
# TransferEntropy
# ---------------------------------------------------------------------------


class TransferEntropy:
    """Transfer entropy measuring directional information flow.

    Transfer entropy (TE) quantifies how much knowing the past of the
    weather series (X) reduces uncertainty about the future of the price
    series (Y), *beyond* what the past of Y already reveals:

        TE(X -> Y) = H(Y_t | Y_{t-1}) - H(Y_t | Y_{t-1}, X_{t-1})

    If TE > 0, past weather carries predictive information about future
    prices that is not redundant with the price series' own history.

    **Key advantage over Granger causality:** Granger causality fits
    *linear* autoregressive models, so it misses non-linear predictive
    relationships (e.g., drought stress has a threshold effect on crop
    yields -- mild dryness is irrelevant, but crossing a critical soil
    moisture level causes sharp price spikes).  Transfer entropy captures
    these non-linear interactions because it is based on the full joint
    probability distribution, not a parametric model.

    Implementation
    --------------
    1. Construct lagged vectors: Y_t (price at time t), Y_{t-lag}
       (price at t-lag), X_{t-lag} (weather at t-lag).
    2. Discretize each into equal-frequency bins.
    3. Compute TE = H(Y_t | Y_{t-lag}) - H(Y_t | Y_{t-lag}, X_{t-lag})
       using binned conditional entropy estimates.
    4. Assess significance via a permutation test: shuffle X_{t-lag}
       1000 times and recompute TE each time.

    Parameters
    ----------
    lag : int
        Time lag for the transfer entropy calculation.  Passed via
        ``**kwargs`` to :meth:`run`; defaults to 1.
    n_bins : int
        Number of equal-frequency bins.  Defaults to 20.
    n_permutations : int
        Number of permutation shuffles.  Defaults to 1000.
    """

    @property
    def name(self) -> str:
        """Short identifier for this test."""
        return "transfer_entropy"

    @property
    def description(self) -> str:
        """One-line description of what this test measures."""
        return (
            "Measures non-linear directional information flow from weather "
            "to price using binned transfer entropy."
        )

    def minimum_observations(self, **kwargs: object) -> int:
        """Minimum data points needed for 3-D binning.

        Transfer entropy requires a 3-D joint histogram (Y_t, Y_{t-lag},
        X_{t-lag}).  With 20 bins per dimension that is 8000 cells, so we
        need a generous sample.  200 is the practical lower bound.

        Returns
        -------
        int
            200.
        """
        return 200

    def run(self, pair: AlignedPair, **kwargs: object) -> TestResult:
        """Compute transfer entropy from weather to price.

        Parameters
        ----------
        pair:
            Aligned weather and price series.
        **kwargs:
            ``lag`` (int, default 1): time lag in periods.
            ``n_bins`` (int, default 20): number of quantile bins.
            ``n_permutations`` (int, default 1000): permutation count.

        Returns
        -------
        TestResult
            ``statistic`` is the TE value in nats, ``effect_size`` is
            also the TE value, ``optimal_lag`` is the lag used, and
            ``p_value`` comes from the permutation test.
        """
        lag: int = int(kwargs.get("lag", 1))  # type: ignore[arg-type]
        n_bins_requested: int = int(kwargs.get("n_bins", 20))  # type: ignore[arg-type]
        n_permutations: int = int(kwargs.get("n_permutations", 1000))  # type: ignore[arg-type]

        weather = pair.weather.series.values.astype(float)
        price = pair.price.series.values.astype(float)

        n_obs = len(weather)
        min_obs = self.minimum_observations()
        if n_obs < min_obs:
            logger.warning(
                "Transfer entropy requires at least %d observations, got %d",
                min_obs,
                n_obs,
            )
            return TestResult(
                test_name=self.name,
                statistic=0.0,
                p_value=1.0,
                confidence=Confidence.NONE,
                effect_size=0.0,
                optimal_lag=lag,
                details={"error": f"Insufficient observations: {n_obs} < {min_obs}"},
            )

        # Construct lagged vectors.
        # Y_t: price[lag:]         -- the value we want to predict
        # Y_past: price[:-lag]     -- past price (Y_{t-lag})
        # X_past: weather[:-lag]   -- past weather (X_{t-lag})
        y_t = price[lag:]
        y_past = price[:-lag]
        x_past = weather[:-lag]

        # Adaptive bin count: cap so that we average at least 5 observations
        # per cell in the 3-D histogram (n_bins^3 cells).
        n_lagged = len(y_t)
        n_bins = min(n_bins_requested, max(2, int(np.cbrt(n_lagged / 5))))

        # Discretize all three into equal-frequency bins.
        b_yt = _equal_frequency_bins(y_t, n_bins)
        b_ypast = _equal_frequency_bins(y_past, n_bins)
        b_xpast = _equal_frequency_bins(x_past, n_bins)

        # TE = H(Y_t | Y_past) - H(Y_t | Y_past, X_past)
        te_observed = self._compute_te(b_yt, b_ypast, b_xpast, n_bins)

        # Permutation test: shuffle X_past, recompute TE.
        rng = np.random.default_rng(seed=42)
        te_permuted = np.empty(n_permutations, dtype=float)
        for i in range(n_permutations):
            b_xpast_shuffled = rng.permutation(b_xpast)
            te_permuted[i] = self._compute_te(
                b_yt, b_ypast, b_xpast_shuffled, n_bins
            )

        # p-value: fraction of permuted TE >= observed TE.
        p_value = float(np.mean(te_permuted >= te_observed))

        logger.info(
            "Transfer entropy (lag=%d): TE=%.6f nats, p=%.4f (permutation test, n=%d)",
            lag,
            te_observed,
            p_value,
            n_permutations,
        )

        confidence = p_value_to_confidence(p_value, effect_size=te_observed)

        return TestResult(
            test_name=self.name,
            statistic=te_observed,
            p_value=p_value,
            confidence=confidence,
            effect_size=te_observed,
            optimal_lag=lag,
            details={
                "lag": lag,
                "n_bins": n_bins,
                "n_permutations": n_permutations,
                "te_nats": te_observed,
                "permuted_te_mean": float(np.mean(te_permuted)),
                "permuted_te_std": float(np.std(te_permuted)),
                "permuted_te_max": float(np.max(te_permuted)),
                "n_lagged_observations": len(y_t),
                "unit": "nats",
            },
        )

    @staticmethod
    def _compute_te(
        b_yt: np.ndarray,
        b_ypast: np.ndarray,
        b_xpast: np.ndarray,
        n_bins: int,
    ) -> float:
        """Compute transfer entropy from pre-binned arrays.

        TE(X -> Y) = H(Y_t | Y_past) - H(Y_t | Y_past, X_past)

        Parameters
        ----------
        b_yt:
            Bin labels for Y at time t (the target).
        b_ypast:
            Bin labels for Y at time t-lag (past price).
        b_xpast:
            Bin labels for X at time t-lag (past weather).
        n_bins:
            Number of bins per dimension.

        Returns
        -------
        float
            Transfer entropy in nats (clamped to >= 0).
        """
        h_yt_given_ypast = _conditional_entropy_yz_given_z(b_yt, b_ypast, n_bins)
        h_yt_given_ypast_xpast = _conditional_entropy_y_given_wz(
            b_yt, b_xpast, b_ypast, n_bins
        )

        te = h_yt_given_ypast - h_yt_given_ypast_xpast
        return max(te, 0.0)
