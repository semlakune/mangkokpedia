"""Shared pytest configuration for the mangkokpedia backend test suite.

Registers a Hypothesis profile named ``mangkokpedia`` with the testing-strategy
defaults from the design document (``max_examples=100`` for property-based tests
and ``deadline=None`` so generators that allocate images or run model code are
not flagged as slow on CI).  The profile is loaded immediately on import so any
test module that pulls in Hypothesis sees the configured settings.
"""

from __future__ import annotations

from hypothesis import settings


PROFILE_NAME = "mangkokpedia"


settings.register_profile(
    PROFILE_NAME,
    max_examples=100,
    deadline=None,
)
settings.load_profile(PROFILE_NAME)
