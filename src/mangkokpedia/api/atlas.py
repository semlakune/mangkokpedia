"""Atlas_Service — summary projection of the educational records.

The atlas list is a deliberately thin projection over
:class:`mangkokpedia.api.education.EducationService` so that there is a
single source of truth for both the per-style detail endpoint and the
encyclopedia-style list endpoint. The projection enforces the wire
constraints on ``description`` length and ``key_features`` count from
Requirement 6.2:

* ``description`` is truncated to at most 280 characters at the last
  whitespace boundary ``<= 277``, with ``"..."`` appended. When no
  whitespace exists in the first 277 characters, the description is
  hard-truncated at index 277 and ``"..."`` is appended (yielding a
  280-character string).
* ``key_features`` is capped to the first six items in source order.

Sort order is canonical style id (alphabetical), inherited unchanged
from :meth:`EducationService.all`.

Wiring from codec output
------------------------
``AtlasService`` is constructed from an ``EducationService``; the two
share the same merged record set produced by
:func:`mangkokpedia.data.codec.merge`. See
:func:`mangkokpedia.api.education.services_from_codec` for the full
codec-to-services wiring.
"""

from __future__ import annotations

from dataclasses import dataclass

from mangkokpedia.api.education import EducationService
from mangkokpedia.data.codec import EducationRecord


__all__ = [
    "AtlasEntry",
    "AtlasService",
]


# --- Truncation rule constants -----------------------------------------------

_DESCRIPTION_MAX: int = 280
"""Hard upper bound on an :class:`AtlasEntry` description (Requirement 6.2)."""

_DESCRIPTION_TRUNCATE_AT: int = 277
"""Maximum boundary index searched when truncating: leaves room for the
trailing ``"..."`` ellipsis so the output stays ``<= _DESCRIPTION_MAX``."""

_ELLIPSIS: str = "..."

_KEY_FEATURES_MAX: int = 6
"""Maximum ``key_features`` length on an :class:`AtlasEntry` (Requirement 6.2)."""


@dataclass(frozen=True)
class AtlasEntry:
    """A single summary entry for the atlas list endpoint.

    Field shapes mirror :class:`mangkokpedia.api.schemas.AtlasEntryResponse`
    so the route handler can pass an ``AtlasEntry`` straight into the
    Pydantic model without further transformation.
    """

    style: str
    display_name: str
    region: str
    description: str  # length <= 280, ellipsised when truncated
    key_features: tuple[str, ...]  # 1 <= len <= 6
    sample_photo_url: str


class AtlasService:
    """Projection of ``EducationService`` records onto :class:`AtlasEntry`.

    The service does no I/O; :meth:`list` simply walks the underlying
    education records (in canonical order) and applies the truncation
    rules.
    """

    __slots__ = ("_education",)

    def __init__(self, education: EducationService) -> None:
        self._education = education

    def list(self) -> tuple[AtlasEntry, ...]:
        """Return the atlas entries for all canonical styles.

        Output is ordered by canonical style id (i.e. the order of
        :data:`mangkokpedia.data.codec.CANONICAL_STYLES`, which is
        already alphabetical), inherited from
        :meth:`EducationService.all`.
        """

        return tuple(
            _project(record) for record in self._education.all()
        )


# --- Internal helpers --------------------------------------------------------


def _project(record: EducationRecord) -> AtlasEntry:
    return AtlasEntry(
        style=record.style,
        display_name=record.display_name,
        region=record.region,
        description=_truncate_description(record.description),
        key_features=record.key_features[:_KEY_FEATURES_MAX],
        sample_photo_url=record.sample_photo_url,
    )


def _truncate_description(description: str) -> str:
    """Apply the atlas description truncation rule.

    Short descriptions (``len <= 280``) are returned unchanged.

    For longer descriptions, search ``description[: _DESCRIPTION_TRUNCATE_AT + 1]``
    (i.e. indices ``0 .. 277``) for the rightmost whitespace character.
    If found at index ``boundary``, the result is
    ``description[:boundary].rstrip() + "..."``, which is at most
    ``boundary + 3 <= 280`` characters long. If no whitespace exists in
    that prefix, hard-truncate at ``_DESCRIPTION_TRUNCATE_AT`` and
    append ``"..."``, yielding exactly ``_DESCRIPTION_MAX`` characters.
    """

    if len(description) <= _DESCRIPTION_MAX:
        return description

    # Search the inclusive prefix [0, _DESCRIPTION_TRUNCATE_AT] for the
    # rightmost whitespace character. ``str.isspace`` matches the same
    # set ``re.match(r"\s")`` would, including non-breaking and unicode
    # whitespace, which is the right thing to do for Bahasa Indonesia
    # content that may contain pasted-in NBSPs.
    for index in range(_DESCRIPTION_TRUNCATE_AT, -1, -1):
        if description[index].isspace():
            return description[:index].rstrip() + _ELLIPSIS

    return description[:_DESCRIPTION_TRUNCATE_AT] + _ELLIPSIS
