"""API configuration loaded from process environment.

This module is the single source of truth for the runtime API's
process-level configuration. It is read at startup by
:func:`mangkokpedia.api.app.create_app` and never mutated thereafter:
the resulting :class:`AppConfig` instance is a frozen dataclass and the
relevant fields are projected onto ``app.state`` for read-only access
inside route handlers.

The loader covers Requirements 3.4, 3.5, and 11.5:

* :data:`MANGKOKPEDIA_CONFIDENCE_THRESHOLD` -- floating-point, default
  ``0.5``, must lie in the closed interval ``[0.0, 1.0]``. On parse
  failure or out-of-range value the loader raises
  :class:`ConfigError` naming the env var and the offending value, so
  that ``create_app`` can surface a hard startup failure rather than
  silently coercing the threshold (Requirement 3.5).
* :data:`MANGKOKPEDIA_CORS_ORIGINS` -- comma-separated allow-list of
  origin strings, default empty (no CORS middleware registered). Used
  to wire ``CORSMiddleware`` so that only the listed origins receive
  preflight 200s (Requirement 11.5).
* :data:`MANGKOKPEDIA_MODEL_DIR` -- optional filesystem path to the
  versioned model artifact directory (``weights.pth``,
  ``label_map.json``, ``metadata.json``). When unset the field is
  ``None`` and ``create_app`` skips the classifier load entirely so
  ``/health`` reports 503 (Requirement 11.2). When set, the path is
  passed to :meth:`Classifier.load`; missing/corrupt artifacts are
  caught at the route layer and demoted to the same 503 path.

Two additional, optional env vars override the on-disk locations of
the codec inputs:

* :data:`MANGKOKPEDIA_TAXONOMY_PATH` -- override for
  ``data/annotations/style_taxonomy.json``.
* :data:`MANGKOKPEDIA_DESCRIPTIONS_PATH` -- override for
  ``data/external/style_descriptions.json``.

These exist so that test fixtures and bundled deployments can point
``create_app`` at alternate codec inputs without code changes.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = (
    "AppConfig",
    "ConfigError",
    "ENV_CONFIDENCE_THRESHOLD",
    "ENV_CORS_ORIGINS",
    "ENV_MODEL_DIR",
    "ENV_TAXONOMY_PATH",
    "ENV_DESCRIPTIONS_PATH",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_TAXONOMY_PATH",
    "DEFAULT_DESCRIPTIONS_PATH",
    "load_config",
)


# --- Environment variable names --------------------------------------------

ENV_CONFIDENCE_THRESHOLD: str = "MANGKOKPEDIA_CONFIDENCE_THRESHOLD"
ENV_CORS_ORIGINS: str = "MANGKOKPEDIA_CORS_ORIGINS"
ENV_MODEL_DIR: str = "MANGKOKPEDIA_MODEL_DIR"
ENV_TAXONOMY_PATH: str = "MANGKOKPEDIA_TAXONOMY_PATH"
ENV_DESCRIPTIONS_PATH: str = "MANGKOKPEDIA_DESCRIPTIONS_PATH"


# --- Defaults --------------------------------------------------------------

DEFAULT_CONFIDENCE_THRESHOLD: float = 0.5
"""Default top-1 confidence threshold (Requirement 3.4)."""

DEFAULT_TAXONOMY_PATH: Path = Path("data/annotations/style_taxonomy.json")
"""On-disk taxonomy JSON consumed by ``Style_Taxonomy_Codec`` at startup."""

DEFAULT_DESCRIPTIONS_PATH: Path = Path("data/external/style_descriptions.json")
"""On-disk description JSON consumed by ``Style_Taxonomy_Codec`` at startup."""


# --- Errors ----------------------------------------------------------------


class ConfigError(Exception):
    """Raised by :func:`load_config` for any unparseable or out-of-range
    environment variable.

    Attributes
    ----------
    env_var:
        The name of the offending environment variable, e.g.
        ``"MANGKOKPEDIA_CONFIDENCE_THRESHOLD"``. Always present so
        operators can grep logs.
    value:
        The raw string value as read from the environment, or ``None``
        when the variable was unset and the validation failure is about
        a missing-but-required input. The string is reproduced verbatim
        because Requirement 3.5 wants the offending value identified.
    reason:
        Short, human-readable description of why the value was
        rejected. Composed into the exception's string representation.
    """

    def __init__(self, env_var: str, value: str | None, reason: str) -> None:
        self.env_var = env_var
        self.value = value
        self.reason = reason
        rendered_value = "<unset>" if value is None else repr(value)
        super().__init__(f"{env_var}={rendered_value}: {reason}")


# --- AppConfig dataclass ---------------------------------------------------


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for the FastAPI service.

    Construct via :func:`load_config` for production wiring. Tests are
    free to instantiate directly to inject paths and thresholds.

    Attributes
    ----------
    confidence_threshold:
        Top-1 confidence threshold in ``[0.0, 1.0]`` (Requirement 3.4).
    cors_origins:
        Allow-list of origin strings for ``CORSMiddleware``. An empty
        tuple means no middleware is registered (Requirement 11.5).
    model_dir:
        Path to the model artifact directory, or ``None`` when no model
        directory is configured. ``None`` means ``create_app`` skips the
        classifier load entirely so ``/health`` reports 503
        (Requirement 11.2).
    taxonomy_path:
        On-disk taxonomy JSON path consumed by the codec.
    descriptions_path:
        On-disk descriptions JSON path consumed by the codec.
    """

    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    cors_origins: tuple[str, ...] = ()
    model_dir: Path | None = None
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH
    descriptions_path: Path = DEFAULT_DESCRIPTIONS_PATH

    def __post_init__(self) -> None:
        # Defensive validation for direct construction. ``load_config``
        # already enforces the same invariants but an AppConfig built
        # in-process (e.g., in a test) should also fail fast on a bad
        # threshold rather than silently accepting it.
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ConfigError(
                env_var=ENV_CONFIDENCE_THRESHOLD,
                value=repr(self.confidence_threshold),
                reason=(
                    "confidence_threshold must be in the closed interval "
                    "[0.0, 1.0]"
                ),
            )


# --- Loader ----------------------------------------------------------------


def load_config(env: Mapping[str, str] | None = None) -> AppConfig:
    """Build an :class:`AppConfig` from a mapping of environment variables.

    Parameters
    ----------
    env:
        Mapping to read from. Defaults to :data:`os.environ`. Tests
        pass a plain ``dict`` so they can exercise specific values
        without mutating process state.

    Raises
    ------
    ConfigError
        If :data:`MANGKOKPEDIA_CONFIDENCE_THRESHOLD` is set but cannot
        be parsed as a float, or its parsed value is outside the closed
        interval ``[0.0, 1.0]``. Other variables fall back to their
        defaults silently when unset; only the confidence threshold is
        gated by Requirement 3.5.
    """

    source = os.environ if env is None else env

    confidence_threshold = _parse_confidence_threshold(
        source.get(ENV_CONFIDENCE_THRESHOLD)
    )
    cors_origins = _parse_cors_origins(source.get(ENV_CORS_ORIGINS))
    model_dir = _parse_optional_path(source.get(ENV_MODEL_DIR))
    taxonomy_path = (
        _parse_optional_path(source.get(ENV_TAXONOMY_PATH))
        or DEFAULT_TAXONOMY_PATH
    )
    descriptions_path = (
        _parse_optional_path(source.get(ENV_DESCRIPTIONS_PATH))
        or DEFAULT_DESCRIPTIONS_PATH
    )

    return AppConfig(
        confidence_threshold=confidence_threshold,
        cors_origins=cors_origins,
        model_dir=model_dir,
        taxonomy_path=taxonomy_path,
        descriptions_path=descriptions_path,
    )


# --- Per-variable parsers --------------------------------------------------


def _parse_confidence_threshold(raw: str | None) -> float:
    """Parse :data:`MANGKOKPEDIA_CONFIDENCE_THRESHOLD`.

    Treats unset and empty-string as "use the default" so an operator
    can blank out the var without triggering a startup failure. Any
    other unparseable or out-of-range value raises :class:`ConfigError`
    naming the env var and the offending value verbatim, satisfying
    Requirement 3.5.
    """

    if raw is None or raw == "":
        return DEFAULT_CONFIDENCE_THRESHOLD

    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(
            env_var=ENV_CONFIDENCE_THRESHOLD,
            value=raw,
            reason="value is not parseable as a floating-point number",
        ) from None

    # NaN compares false to every bound check below; reject explicitly
    # so the error message names the right failure mode.
    if value != value:  # noqa: PLR0124 - NaN check, intentional
        raise ConfigError(
            env_var=ENV_CONFIDENCE_THRESHOLD,
            value=raw,
            reason="value is NaN; must be a finite number in [0.0, 1.0]",
        )
    if not 0.0 <= value <= 1.0:
        raise ConfigError(
            env_var=ENV_CONFIDENCE_THRESHOLD,
            value=raw,
            reason="value is outside the closed interval [0.0, 1.0]",
        )
    return value


def _parse_cors_origins(raw: str | None) -> tuple[str, ...]:
    """Parse :data:`MANGKOKPEDIA_CORS_ORIGINS`.

    Splits on ``","``, strips surrounding whitespace per entry, and
    drops empty entries. Returns an empty tuple when the variable is
    unset or contains only whitespace and separators; in that case
    ``create_app`` does not register ``CORSMiddleware`` at all, which
    is the safe default for Requirement 11.5 (no allow-listed origins
    means no cross-origin requests are permitted).
    """

    if raw is None:
        return ()
    return tuple(entry.strip() for entry in raw.split(",") if entry.strip())


def _parse_optional_path(raw: str | None) -> Path | None:
    """Parse an optional path-valued env var.

    Returns ``None`` when the variable is unset or empty so that the
    loader can apply per-field default handling. The path is *not*
    required to exist; that check is the responsibility of whichever
    component consumes the path (``Classifier.load`` for ``model_dir``;
    the codec for taxonomy/descriptions).
    """

    if raw is None or raw == "":
        return None
    return Path(raw)
