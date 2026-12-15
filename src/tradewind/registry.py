"""Generic plugin registry with entry-point discovery.

Each extensible component in tradewind (data sources, statistical tests,
validators, signal generators, reporters) uses a Registry instance. Built-in
implementations register at import time. Third-party plugins register via
entry points in their pyproject.toml.

Usage:
    tests = Registry[StatisticalTest]("tradewind.tests")
    tests.register("pearson", PearsonCorrelation())
    tests.get("pearson").run(pair)

Third-party entry point:
    # In a plugin's pyproject.toml:
    [project.entry-points."tradewind.tests"]
    my_test = "my_package:MyCustomTest"
"""

from __future__ import annotations

import importlib.metadata
import logging
from typing import Generic, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class Registry(Generic[T]):
    """A named, generic registry that maps string keys to plugin instances.

    Type parameter *T* is the interface that every registered plugin must
    satisfy (enforced by convention, not at runtime).
    """

    def __init__(self, entry_point_group: str) -> None:
        """Create a new registry.

        Parameters
        ----------
        entry_point_group:
            The entry-point group name used for automatic discovery
            (e.g. ``"tradewind.tests"``).
        """
        self._group: str = entry_point_group
        self._plugins: dict[str, T] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(self, name: str, instance: T) -> None:
        """Register a plugin under *name*.

        Parameters
        ----------
        name:
            Unique lookup key for the plugin.
        instance:
            The plugin object to register.
        """
        self._plugins[name] = instance

    def get(self, name: str) -> T:
        """Return the plugin registered under *name*.

        Raises
        ------
        KeyError
            If *name* has not been registered. The error message lists all
            available plugins to help the caller fix the typo.
        """
        try:
            return self._plugins[name]
        except KeyError:
            available = ", ".join(sorted(self._plugins)) or "(none)"
            raise KeyError(
                f"No plugin named {name!r} in registry {self._group!r}. "
                f"Available: {available}"
            ) from None

    def list_all(self) -> dict[str, T]:
        """Return a copy of all registered plugins."""
        return dict(self._plugins)

    def discover(self) -> None:
        """Load plugins advertised via entry points for this registry's group.

        Each entry point is expected to resolve to a callable that returns
        an instance of *T* (typically a class). Entry points that fail to
        load are logged as warnings and skipped so one broken plugin does
        not take down the whole application.
        """
        eps = importlib.metadata.entry_points(group=self._group)
        for ep in eps:
            try:
                plugin = ep.load()
                self.register(ep.name, plugin)
            except ImportError as exc:
                logger.warning(
                    "Failed to load entry point %r from group %r: %s",
                    ep.name,
                    self._group,
                    exc,
                )

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __contains__(self, name: str) -> bool:
        """Return ``True`` if *name* is registered."""
        return name in self._plugins

    def __len__(self) -> int:
        """Return the number of registered plugins."""
        return len(self._plugins)

    def __repr__(self) -> str:
        return (
            f"Registry(group={self._group!r}, plugins={list(self._plugins)})"
        )
