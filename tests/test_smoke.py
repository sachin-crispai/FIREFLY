"""Smoke test — must always pass."""
import importlib


def test_package_imports():
    mod = importlib.import_module("firefly")
    assert mod.__version__
