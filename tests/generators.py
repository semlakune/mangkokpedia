"""Hypothesis strategy placeholders for the mangkokpedia backend test suite.

Each strategy below is intentionally a no-op stub: the property-based tests in
later tasks will fill these in with concrete generators (probability vectors,
encoded image payloads, taxonomy/description objects, manifest rows).  The
placeholders exist now so that imports in upcoming test modules resolve and so
that the public surface of ``tests.generators`` is stable from task 1.2 onward.

Calling any of these strategies before its real implementation lands raises
``NotImplementedError`` with a pointer to the task that fills it in.
"""

from __future__ import annotations

from hypothesis import strategies as st


def _todo(name: str, task: str) -> st.SearchStrategy:
    """Return a strategy that fails with a helpful message until implemented."""

    def _raise(_: object) -> object:
        raise NotImplementedError(
            f"tests.generators.{name} is a placeholder; implement in {task}."
        )

    # ``st.nothing()`` would silently filter out every example, which produces
    # confusing ``Unsatisfied`` failures.  Mapping over a single value lets the
    # error surface the moment a test actually draws from the strategy.
    return st.just(None).map(_raise)


def probability_distribution() -> st.SearchStrategy:
    """Length-8 probability vectors summing to 1.0 (filled in task 6.2)."""
    return _todo("probability_distribution", "task 6.2")


def valid_image_bytes() -> st.SearchStrategy:
    """Encoded image payloads accepted by Photo_Validator (filled in task 4.2)."""
    return _todo("valid_image_bytes", "task 4.2")


def invalid_image_bytes() -> st.SearchStrategy:
    """Encoded payloads that violate exactly one validation rule (filled in task 4.2)."""
    return _todo("invalid_image_bytes", "task 4.2")


def taxonomy_object() -> st.SearchStrategy:
    """In-memory ``Taxonomy`` instances with the canonical 8 keys (filled in task 2.2)."""
    return _todo("taxonomy_object", "task 2.2")


def description_object() -> st.SearchStrategy:
    """In-memory ``DescriptionDocument`` instances (filled in task 2.2)."""
    return _todo("description_object", "task 2.2")


def manifest_row() -> st.SearchStrategy:
    """Valid ``LabelsManifestRow`` instances (filled in task 3.2)."""
    return _todo("manifest_row", "task 3.2")


__all__ = [
    "probability_distribution",
    "valid_image_bytes",
    "invalid_image_bytes",
    "taxonomy_object",
    "description_object",
    "manifest_row",
]
