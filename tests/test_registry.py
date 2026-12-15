"""Tests for tradewind.registry.Registry."""

from __future__ import annotations

import pytest

from tradewind.registry import Registry


@pytest.fixture()
def registry() -> Registry[str]:
    """Return a fresh Registry for testing."""
    return Registry[str]("tradewind.test_plugins")


class TestRegistry:
    def test_register_and_get(self, registry: Registry[str]):
        registry.register("alpha", "plugin_alpha")
        assert registry.get("alpha") == "plugin_alpha"

    def test_get_missing_raises(self, registry: Registry[str]):
        registry.register("alpha", "plugin_alpha")
        with pytest.raises(KeyError, match="No plugin named 'missing'"):
            registry.get("missing")
        # The error message should list available plugins.
        with pytest.raises(KeyError, match="alpha"):
            registry.get("missing")

    def test_list_all(self, registry: Registry[str]):
        registry.register("a", "1")
        registry.register("b", "2")
        registry.register("c", "3")
        all_plugins = registry.list_all()
        assert all_plugins == {"a": "1", "b": "2", "c": "3"}

    def test_list_all_returns_copy(self, registry: Registry[str]):
        registry.register("a", "1")
        snapshot = registry.list_all()
        snapshot["injected"] = "bad"
        # Internal state must be unaffected.
        assert "injected" not in registry.list_all()

    def test_contains(self, registry: Registry[str]):
        registry.register("present", "yes")
        assert "present" in registry
        assert "absent" not in registry

    def test_len(self, registry: Registry[str]):
        assert len(registry) == 0
        registry.register("x", "1")
        assert len(registry) == 1
        registry.register("y", "2")
        assert len(registry) == 2

    def test_register_overwrites(self, registry: Registry[str]):
        registry.register("dup", "first")
        registry.register("dup", "second")
        assert registry.get("dup") == "second"
        assert len(registry) == 1

    def test_repr(self, registry: Registry[str]):
        registry.register("foo", "bar")
        r = repr(registry)
        assert "tradewind.test_plugins" in r
        assert "foo" in r
