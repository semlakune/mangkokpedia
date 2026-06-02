"""Structured logging configuration for the Mangkokpedia API.

This module is the single chokepoint for Requirement 8.2 (privacy of
uploaded photos as it relates to logs). It provides:

* :class:`AllowListJSONFormatter` -- a JSON line formatter that emits the
  standard ``LogRecord`` attributes (timestamp, level, logger, message)
  together with **only** the application-attached extras listed in
  :data:`ALLOWED_EXTRA_FIELDS`. Any other extra attached via
  ``logger.info(..., extra={...})`` is silently dropped at format time.
* :class:`PIIDropFilter` -- a :class:`logging.Filter` subclass that walks
  ``record.__dict__`` and **removes** any attribute whose value is a
  ``bytes``/``bytearray`` instance, a ``PIL.Image.Image`` instance, or a
  ``torch.Tensor`` instance. Each drop increments a module-level counter
  exposed via :func:`get_pii_dropped_count`.
* :func:`configure_logging` -- resets the root logger's handlers and
  installs a single ``StreamHandler`` with the formatter and filter
  attached.

The two layers are belt-and-braces. The formatter alone would already
exclude un-allow-listed fields from JSON output, but the filter runs
**before** any formatter (including third-party handlers a future
operator might attach) and ensures the offending object is detached from
the record entirely, so it cannot leak via ``repr()`` interpolation in
``%(message)s`` or via a misconfigured downstream handler.

TODO (task 12.1): wire :func:`configure_logging` into ``create_app()`` at
startup once the FastAPI app skeleton lands.
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from collections.abc import Iterable
from typing import Any

from PIL import Image

__all__ = [
    "ALLOWED_EXTRA_FIELDS",
    "AllowListJSONFormatter",
    "PIIDropFilter",
    "configure_logging",
    "get_pii_dropped_count",
    "reset_pii_dropped_count",
]


ALLOWED_EXTRA_FIELDS: tuple[str, ...] = (
    "detected_format",
    "byte_size",
    "width",
    "height",
    "inference_ms",
    "predicted_style",
    "low_confidence",
    "model_version",
    "request_id",
)
"""Application-attached extras that the JSON formatter is permitted to emit.

Any other ``extra={...}`` field passed to a logger call is dropped at
format time. This is the second half of Requirement 8.2's enforcement;
the first half (:class:`PIIDropFilter`) physically detaches PII-typed
values from the record before any formatter runs.
"""


# Standard ``LogRecord`` attributes that should never be treated as
# application extras. Any attribute on ``record.__dict__`` whose name is
# not in this set is a candidate for both PII inspection (in the filter)
# and allow-list filtering (in the formatter).
_STANDARD_LOGRECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


# Module-level counter of PII-typed fields dropped by ``PIIDropFilter``.
# Keyed on the field name so operators can later see *which* extras are
# being misused, not just how often it happens. ``get_pii_dropped_count``
# returns the scalar sum for the convenient "did anything get dropped?"
# question that tests typically ask.
_pii_log_dropped: Counter[str] = Counter()


def get_pii_dropped_count() -> int:
    """Return the total number of PII-typed fields dropped from log records."""

    return sum(_pii_log_dropped.values())


def reset_pii_dropped_count() -> None:
    """Reset the PII-dropped counter. Intended for test isolation."""

    _pii_log_dropped.clear()


def _is_pii_value(value: Any) -> bool:
    """Return True if ``value`` is a type we never want in log records.

    Detection is structural where possible:

    * ``bytes`` and ``bytearray`` -- raw upload payloads, encoded images.
    * ``PIL.Image.Image`` -- decoded photos.
    * ``torch.Tensor`` -- preprocessed inference tensors.

    The torch check is performed by inspecting ``type(value).__module__``
    and ``type(value).__name__`` so this module does not have to import
    torch at log-config time. That matters because ``configure_logging``
    runs very early in process startup, before the (slow) torch import
    has had a chance to complete.
    """

    if isinstance(value, (bytes, bytearray)):
        return True
    if isinstance(value, Image.Image):
        return True
    value_type = type(value)
    type_module = getattr(value_type, "__module__", "") or ""
    type_name = getattr(value_type, "__name__", "") or ""
    if type_module.startswith("torch") and type_name == "Tensor":
        return True
    return False


class PIIDropFilter(logging.Filter):
    """Strip PII-typed fields from a log record before it is formatted.

    The filter walks every attribute on ``record.__dict__`` whose name is
    not a standard ``LogRecord`` attribute, deletes any whose value is a
    PII-typed instance (see :func:`_is_pii_value`), and increments the
    module-level :data:`_pii_log_dropped` counter for each removed field.

    The filter always returns ``True`` -- it never suppresses the entire
    record. The intent is to scrub fields that should not have been
    attached, not to silence the call site.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D401 - logging API
        # Materialize the candidate names up front because we mutate
        # ``record.__dict__`` inside the loop.
        candidate_fields: Iterable[str] = [
            field
            for field in record.__dict__
            if field not in _STANDARD_LOGRECORD_ATTRS
        ]
        for field in candidate_fields:
            value = record.__dict__[field]
            if _is_pii_value(value):
                del record.__dict__[field]
                _pii_log_dropped[field] += 1
        return True


class AllowListJSONFormatter(logging.Formatter):
    """JSON line formatter restricted to an allow-list of application extras.

    Every record produces a single-line JSON object containing the
    standard fields ``time``, ``level``, ``logger``, ``msg`` plus any
    field from :data:`ALLOWED_EXTRA_FIELDS` that is present on the
    record. All other extras are silently dropped.

    ``ensure_ascii=False`` so Bahasa Indonesia copy is emitted as UTF-8
    rather than escaped ``\\uXXXX`` sequences.
    """

    # ISO 8601 with millisecond precision and a trailing ``Z`` for UTC.
    # Using ``logging.Formatter.formatTime`` with ``%(asctime)s`` would
    # default to local time without a timezone designator, which is
    # ambiguous in shipped logs.
    default_time_format = "%Y-%m-%dT%H:%M:%S"
    default_msec_format = "%s.%03dZ"

    def format(self, record: logging.LogRecord) -> str:
        # ``record.getMessage()`` applies positional args (``%`` style)
        # if any are present, matching the behavior of the default
        # formatter for ``%(message)s``.
        payload: dict[str, Any] = {
            "time": self.formatTime(record, self.default_time_format),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        for field in ALLOWED_EXTRA_FIELDS:
            if field in record.__dict__:
                payload[field] = record.__dict__[field]

        if record.exc_info:
            # ``formatException`` returns a multiline traceback string;
            # we keep it as a single JSON field so the line stays
            # parseable. Newlines are preserved inside the JSON string
            # value, not in the surrounding line.
            payload["exc_info"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False)


def configure_logging(*, level: int = logging.INFO) -> None:
    """Install the allow-list JSON formatter and PII drop filter on the root logger.

    Existing handlers on the root logger are removed first so this
    function is idempotent across multiple ``create_app`` invocations
    (e.g., during tests). A single ``StreamHandler`` writing to
    ``sys.stderr`` is then attached, with the JSON formatter and the PII
    drop filter bolted on.

    Parameters
    ----------
    level:
        Root logger level. Defaults to :data:`logging.INFO`.
    """

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(AllowListJSONFormatter())
    handler.addFilter(PIIDropFilter())

    root.addHandler(handler)
    root.setLevel(level)
