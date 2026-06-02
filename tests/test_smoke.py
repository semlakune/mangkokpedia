"""Smoke test: the ``mangkokpedia`` package is importable.

Validates that ``pyproject.toml`` packaging plus ``[tool.pytest.ini_options]
pythonpath`` are wired correctly so subsequent task modules can rely on
``import mangkokpedia`` resolving in any test environment.
"""

from __future__ import annotations


def test_mangkokpedia_package_importable() -> None:
    import mangkokpedia

    assert mangkokpedia is not None
