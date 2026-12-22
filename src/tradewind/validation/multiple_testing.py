"""Multiple hypothesis correction for families of statistical tests.

When many weather-commodity pairs are tested simultaneously, some will
appear significant by chance alone.  This module applies Bonferroni and
Benjamini-Hochberg FDR corrections to guard against false discoveries.
"""
from __future__ import annotations

import logging

import numpy as np
from statsmodels.stats.multitest import multipletests

from tradewind.types import AlignedPair, TestResult, ValidationResult

logger = logging.getLogger(__name__)


class MultipleTestingCorrector:
    """Multiple hypothesis testing correction.

    If you test 50 weather-commodity pairs, some will look significant by
    chance. Bonferroni divides the significance threshold by the number of
    tests. FDR (Benjamini-Hochberg) is less conservative. Both prevent you
    from fooling yourself.

    When called with a single TestResult and no additional ``results``,
    correction is skipped and robustness is based on the raw p-value.
    When a list of ``results`` is supplied via kwargs, both Bonferroni and
    BH corrections are applied to the full family and the corrected
    p-value for the original result is reported.

    Parameters (via ``**kwargs``)
    -----------------------------
    results : list[TestResult]
        The full family of test results (including the original).  When
        omitted, only the single *result* argument is evaluated.
    significance_level : float
        Threshold for robustness (default 0.05).
    """

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Short identifier for this validator."""
        return "multiple_testing_correction"

    @property
    def description(self) -> str:
        """One-line description of this validator."""
        return (
            "Bonferroni and Benjamini-Hochberg FDR correction for "
            "multiple hypothesis testing."
        )

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def validate(
        self,
        pair: AlignedPair,
        test: object,
        result: TestResult,
        **kwargs: object,
    ) -> ValidationResult:
        """Apply multiple-testing correction.

        Parameters
        ----------
        pair:
            Aligned weather-price data (unused, present for protocol
            conformance).
        test:
            The statistical test that produced the results (unused,
            present for protocol conformance).
        result:
            The specific in-sample TestResult to validate.
        **kwargs:
            ``results`` (list[TestResult]) -- the full family.
            ``significance_level`` (float, default 0.05).

        Returns
        -------
        ValidationResult
            ``corrected_p_value`` is the Bonferroni-corrected p-value for
            the original *result*.  ``is_robust`` is True when the
            corrected p-value is below the significance level.
        """
        significance_level: float = float(
            kwargs.get("significance_level", 0.05)  # type: ignore[arg-type]
        )
        family: list[TestResult] | None = kwargs.get("results", None)  # type: ignore[assignment]

        # ----- Single-test shortcut -----------------------------------
        if family is None or len(family) <= 1:
            is_robust = result.p_value < significance_level
            logger.info(
                "Multiple testing: single result, raw p=%.6f, robust=%s",
                result.p_value,
                is_robust,
            )
            return ValidationResult(
                method=self.name,
                is_robust=is_robust,
                original_result=result,
                corrected_p_value=result.p_value,
                details={
                    "n_tests": 1,
                    "note": "No correction applied (single test).",
                },
            )

        # ----- Multi-test correction ----------------------------------
        p_values = np.array([r.p_value for r in family])
        n_tests = len(p_values)

        # Find the index of the original result in the family.
        # Match on test_name + statistic + p_value to handle duplicates.
        target_idx: int | None = None
        for idx, r in enumerate(family):
            if (
                r.test_name == result.test_name
                and r.statistic == result.statistic
                and r.p_value == result.p_value
            ):
                target_idx = idx
                break

        if target_idx is None:
            # Original result not in the family -- prepend it.
            family = [result, *family]
            p_values = np.array([r.p_value for r in family])
            n_tests = len(p_values)
            target_idx = 0

        # Bonferroni correction.
        bonf_reject, bonf_pvals, _, _ = multipletests(
            p_values, alpha=significance_level, method="bonferroni"
        )

        # Benjamini-Hochberg FDR correction.
        fdr_reject, fdr_pvals, _, _ = multipletests(
            p_values, alpha=significance_level, method="fdr_bh"
        )

        corrected_p = float(bonf_pvals[target_idx])
        is_robust = corrected_p < significance_level

        # Build per-test detail table.
        per_test_details: list[dict] = []
        for idx, r in enumerate(family):
            per_test_details.append(
                {
                    "test_name": r.test_name,
                    "raw_p_value": r.p_value,
                    "bonferroni_p_value": float(bonf_pvals[idx]),
                    "fdr_p_value": float(fdr_pvals[idx]),
                    "bonferroni_reject": bool(bonf_reject[idx]),
                    "fdr_reject": bool(fdr_reject[idx]),
                }
            )

        logger.info(
            "Multiple testing: %d tests, raw p=%.6f, bonferroni p=%.6f, "
            "fdr p=%.6f, robust=%s",
            n_tests,
            result.p_value,
            corrected_p,
            float(fdr_pvals[target_idx]),
            is_robust,
        )

        return ValidationResult(
            method=self.name,
            is_robust=is_robust,
            original_result=result,
            corrected_p_value=corrected_p,
            details={
                "n_tests": n_tests,
                "significance_level": significance_level,
                "bonferroni_corrected_p_values": [
                    float(p) for p in bonf_pvals
                ],
                "fdr_corrected_p_values": [float(p) for p in fdr_pvals],
                "per_test": per_test_details,
            },
        )
