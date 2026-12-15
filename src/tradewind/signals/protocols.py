"""Protocol definition for tradewind signal generators.

Signal generators bridge statistical evidence and trading decisions.
They produce actionable signals from weather + price data.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from tradewind.types import AlignedPair, Signal, TestResult


@runtime_checkable
class SignalGenerator(Protocol):
    """Generates trading signals from weather + price data."""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    def generate(
        self,
        pair: AlignedPair,
        test_results: list[TestResult],
        **kwargs: object,
    ) -> list[Signal]: ...
