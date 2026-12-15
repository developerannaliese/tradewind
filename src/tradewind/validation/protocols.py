"""Protocol definition for tradewind validators.

Validators stress-test statistical results to confirm they're real
and not artifacts of overfitting, multiple comparisons, or luck.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from tradewind.types import AlignedPair, TestResult, ValidationResult


@runtime_checkable
class Validator(Protocol):
    """A validation procedure that stress-tests a statistical result."""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    def validate(
        self,
        pair: AlignedPair,
        test: object,  # StatisticalTest — use object to avoid circular import
        result: TestResult,
        **kwargs: object,
    ) -> ValidationResult: ...
