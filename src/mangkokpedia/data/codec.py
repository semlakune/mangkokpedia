"""Style_Taxonomy_Codec — parser and serializer for the on-disk
``Style_Taxonomy`` and ``Style_Description_Document`` JSON files.

This module is the single source of truth for the eight canonical
``Mie_Ayam_Style`` identifiers and is shared between the offline data
pipeline (which writes the files) and the runtime API (which reads
them at startup).

Implementation notes
--------------------
* ``EducationRecord`` is defined here so that ``codec.merge`` can return
  ``tuple[EducationRecord, ...]`` without forming an import cycle with
  ``mangkokpedia.api.education`` (where the ``EducationService`` lives).
  Task 7.1 should re-export ``EducationRecord`` from
  ``mangkokpedia.api.education`` rather than redefine it.
* Canonical serialization rules (Requirement 7.3):
    - UTF-8 encoded, no BOM, with a trailing newline.
    - Top-level keys ordered ascending by canonical style id (which,
      since ``CANONICAL_STYLES`` is alphabetical, is the same as
      ``sorted``).
    - Field order within each entry matches the dataclass declaration.
    - ``json.dumps(..., ensure_ascii=False, separators=(",", ":"),
      indent=2)``.
* Duplicate keys at any nesting level are detected via
  ``json.loads(..., object_pairs_hook=...)`` and converted into
  ``CodecError`` with the offending key reported (Requirement 7.9).
* On any validation failure, the parser raises ``CodecError`` before
  constructing a ``Taxonomy``/``DescriptionDocument`` so a partial
  object is never observable (Requirement 7.6).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = (
    "CANONICAL_STYLES",
    "TaxonomyEntry",
    "DescriptionEntry",
    "Taxonomy",
    "DescriptionDocument",
    "EducationRecord",
    "CodecError",
    "parse_taxonomy",
    "serialize_taxonomy",
    "parse_descriptions",
    "serialize_descriptions",
    "merge",
)


# --- Canonical taxonomy ------------------------------------------------------

CANONICAL_STYLES: tuple[str, ...] = (
    "bakso",
    "bangka",
    "ceker",
    "jakarta_gerobak",
    "pangsit",
    "solo",
    "wonogiri",
    "yamin",
)
"""The eight canonical ``Mie_Ayam_Style`` identifiers, in alphabetical
(canonical) order."""

_CANONICAL_STYLE_SET: frozenset[str] = frozenset(CANONICAL_STYLES)

# Per-entry required field sets, declared in canonical field order so we
# can drive both validation and canonical serialization from the same
# tuple.
_TAXONOMY_FIELDS: tuple[str, ...] = (
    "display_name",
    "region",
    "key_features",
    "sample_photo_url",
)
_DESCRIPTION_FIELDS: tuple[str, ...] = (
    "description",
    "history",
    "where_to_find",
)

# Bounds for ``key_features`` per the TaxonomyEntry contract in the
# design's "Style_Taxonomy_Codec" section: 1..8 non-empty strings.
_KEY_FEATURES_MIN: int = 1
_KEY_FEATURES_MAX: int = 8


# --- Dataclasses -------------------------------------------------------------


@dataclass(frozen=True)
class TaxonomyEntry:
    """One canonical style's taxonomy record."""

    style: str
    display_name: str
    region: str
    key_features: tuple[str, ...]  # 1..8 non-empty
    sample_photo_url: str


@dataclass(frozen=True)
class DescriptionEntry:
    """One canonical style's long-form Bahasa Indonesia narrative."""

    style: str
    description: str  # non-empty
    history: str  # non-empty
    where_to_find: str  # non-empty


@dataclass(frozen=True)
class Taxonomy:
    """In-memory ``Style_Taxonomy`` document.

    ``entries`` is keyed by canonical style id and is required to have
    exactly ``CANONICAL_STYLES`` as its keyset.
    """

    entries: Mapping[str, TaxonomyEntry]


@dataclass(frozen=True)
class DescriptionDocument:
    """In-memory ``Style_Description_Document``.

    ``entries`` is keyed by canonical style id and is required to have
    exactly ``CANONICAL_STYLES`` as its keyset.
    """

    entries: Mapping[str, DescriptionEntry]


@dataclass(frozen=True)
class EducationRecord:
    """The merged per-style record served by ``EducationService`` and
    projected by ``AtlasService``.

    Defined here (rather than in ``mangkokpedia.api.education``) so that
    ``codec.merge`` is the single seam between the on-disk shape and
    the in-memory educational record. Task 7.1 should re-export this
    symbol from ``mangkokpedia.api.education``.
    """

    style: str
    display_name: str
    region: str
    description: str  # Bahasa Indonesia
    key_features: tuple[str, ...]  # 3..8 in production, 1..8 by codec contract
    history: str  # Bahasa Indonesia
    where_to_find: str  # Bahasa Indonesia
    sample_photo_url: str


# --- Errors ------------------------------------------------------------------


class CodecError(Exception):
    """Raised when a taxonomy or description file cannot be parsed.

    Carries enough structured context for the offline tooling and tests
    to localize the failure: ``file_path``, ``style`` (None when the
    error is at the file or top-level-keyset scope), ``field`` (None
    when the error is at the entry or top level), and ``reason``.
    """

    def __init__(
        self,
        file_path: str,
        style: str | None,
        field: str | None,
        reason: str,
    ) -> None:
        self.file_path = file_path
        self.style = style
        self.field = field
        self.reason = reason
        location = file_path
        if style is not None:
            location += f"::{style}"
        if field is not None:
            location += f".{field}"
        super().__init__(f"{location}: {reason}")


class _DuplicateKeyError(Exception):
    """Internal signal raised by the JSON ``object_pairs_hook`` when a
    duplicate key is observed at any nesting level. Always converted
    to ``CodecError`` at the parse boundary."""

    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` that rejects duplicate keys at every
    nesting level (Requirement 7.9)."""

    seen: set[str] = set()
    for key, _ in pairs:
        if key in seen:
            raise _DuplicateKeyError(key)
        seen.add(key)
    return dict(pairs)


# --- Parsing helpers ---------------------------------------------------------


def _load_json_object(path: Path) -> dict[str, Any]:
    """Read, decode, and JSON-parse ``path``. Returns the top-level
    object, or raises ``CodecError`` with file-scoped context."""

    file_path = str(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CodecError(file_path, None, None, f"could not read file: {exc}") from exc

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CodecError(
            file_path, None, None, f"file is not valid UTF-8: {exc}"
        ) from exc

    try:
        data = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except _DuplicateKeyError as exc:
        # Style identifier of a duplicate top-level key matches the
        # canonical style namespace; for nested duplicates we still
        # surface the duplicated key in ``style`` because we don't yet
        # know which entry it belongs to.
        raise CodecError(
            file_path,
            exc.key if exc.key in _CANONICAL_STYLE_SET else None,
            None,
            f"duplicate key: {exc.key!r}",
        ) from None
    except json.JSONDecodeError as exc:
        raise CodecError(
            file_path,
            None,
            None,
            (
                f"invalid JSON: {exc.msg} "
                f"(line {exc.lineno}, column {exc.colno})"
            ),
        ) from exc

    if not isinstance(data, dict):
        raise CodecError(
            file_path, None, None, "top-level value must be a JSON object"
        )
    return data


def _check_canonical_keyset(file_path: str, data: Mapping[str, Any]) -> None:
    """Reject any keyset other than ``CANONICAL_STYLES`` at the top
    level (Requirements 7.7, 7.8). Reports both missing and unexpected
    identifiers."""

    actual = set(data.keys())
    if actual == _CANONICAL_STYLE_SET:
        return
    missing = sorted(_CANONICAL_STYLE_SET - actual)
    unexpected = sorted(actual - _CANONICAL_STYLE_SET)
    raise CodecError(
        file_path,
        None,
        None,
        f"keyset mismatch: missing={missing}, unexpected={unexpected}",
    )


def _check_entry_fields(
    file_path: str,
    style: str,
    raw: Any,
    required: tuple[str, ...],
) -> dict[str, Any]:
    """Confirm an entry is an object with exactly the required fields.
    Returns the entry dict on success."""

    if not isinstance(raw, dict):
        raise CodecError(file_path, style, None, "entry must be a JSON object")

    actual = set(raw.keys())
    expected = set(required)
    if actual == expected:
        return raw

    # Surface the *first* offending field by canonical order so error
    # output is deterministic; missing fields take priority over
    # unexpected ones because they're the more common authoring mistake.
    for name in required:
        if name not in raw:
            raise CodecError(
                file_path, style, name, "missing required field"
            )
    for name in sorted(actual - expected):
        raise CodecError(file_path, style, name, "unexpected field")

    # Unreachable: actual != expected implies one of the loops above.
    raise CodecError(  # pragma: no cover - defensive
        file_path, style, None, "field set mismatch"
    )


def _require_nonempty_string(
    file_path: str, style: str, raw: Mapping[str, Any], field: str
) -> str:
    value = raw[field]
    if not isinstance(value, str):
        raise CodecError(
            file_path,
            style,
            field,
            f"expected string, got {type(value).__name__}",
        )
    if value == "":
        raise CodecError(file_path, style, field, "must be a non-empty string")
    return value


def _require_string_tuple(
    file_path: str,
    style: str,
    raw: Mapping[str, Any],
    field: str,
    *,
    min_len: int,
    max_len: int,
) -> tuple[str, ...]:
    value = raw[field]
    if not isinstance(value, list):
        raise CodecError(
            file_path,
            style,
            field,
            f"expected list of strings, got {type(value).__name__}",
        )
    if not (min_len <= len(value) <= max_len):
        raise CodecError(
            file_path,
            style,
            field,
            f"expected between {min_len} and {max_len} entries, got {len(value)}",
        )
    items: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise CodecError(
                file_path,
                style,
                f"{field}[{index}]",
                f"expected string, got {type(item).__name__}",
            )
        if item == "":
            raise CodecError(
                file_path, style, f"{field}[{index}]", "must be a non-empty string"
            )
        items.append(item)
    return tuple(items)


# --- Per-entry parsers -------------------------------------------------------


def _parse_taxonomy_entry(
    file_path: str, style: str, raw: Any
) -> TaxonomyEntry:
    entry = _check_entry_fields(file_path, style, raw, _TAXONOMY_FIELDS)
    return TaxonomyEntry(
        style=style,
        display_name=_require_nonempty_string(file_path, style, entry, "display_name"),
        region=_require_nonempty_string(file_path, style, entry, "region"),
        key_features=_require_string_tuple(
            file_path,
            style,
            entry,
            "key_features",
            min_len=_KEY_FEATURES_MIN,
            max_len=_KEY_FEATURES_MAX,
        ),
        sample_photo_url=_require_nonempty_string(
            file_path, style, entry, "sample_photo_url"
        ),
    )


def _parse_description_entry(
    file_path: str, style: str, raw: Any
) -> DescriptionEntry:
    entry = _check_entry_fields(file_path, style, raw, _DESCRIPTION_FIELDS)
    return DescriptionEntry(
        style=style,
        description=_require_nonempty_string(file_path, style, entry, "description"),
        history=_require_nonempty_string(file_path, style, entry, "history"),
        where_to_find=_require_nonempty_string(
            file_path, style, entry, "where_to_find"
        ),
    )


# --- Public parse / serialize API -------------------------------------------


def parse_taxonomy(path: Path) -> Taxonomy:
    """Parse a ``Style_Taxonomy`` JSON file.

    Raises ``CodecError`` on any structural or per-entry validation
    failure; never returns a partially populated object.
    """

    file_path = str(path)
    data = _load_json_object(path)
    _check_canonical_keyset(file_path, data)

    entries: dict[str, TaxonomyEntry] = {}
    for style in CANONICAL_STYLES:
        entries[style] = _parse_taxonomy_entry(file_path, style, data[style])
    return Taxonomy(entries=entries)


def parse_descriptions(path: Path) -> DescriptionDocument:
    """Parse a ``Style_Description_Document`` JSON file.

    Raises ``CodecError`` on any structural or per-entry validation
    failure; never returns a partially populated object.
    """

    file_path = str(path)
    data = _load_json_object(path)
    _check_canonical_keyset(file_path, data)

    entries: dict[str, DescriptionEntry] = {}
    for style in CANONICAL_STYLES:
        entries[style] = _parse_description_entry(file_path, style, data[style])
    return DescriptionDocument(entries=entries)


def serialize_taxonomy(tax: Taxonomy) -> bytes:
    """Serialize a ``Taxonomy`` to canonical UTF-8 bytes (no BOM,
    trailing newline). See module docstring for the full ruleset."""

    obj: dict[str, dict[str, Any]] = {}
    for style in CANONICAL_STYLES:
        entry = tax.entries[style]
        obj[style] = {
            "display_name": entry.display_name,
            "region": entry.region,
            "key_features": list(entry.key_features),
            "sample_photo_url": entry.sample_photo_url,
        }
    return _canonical_dumps(obj)


def serialize_descriptions(desc: DescriptionDocument) -> bytes:
    """Serialize a ``DescriptionDocument`` to canonical UTF-8 bytes
    (no BOM, trailing newline). See module docstring for the full
    ruleset."""

    obj: dict[str, dict[str, Any]] = {}
    for style in CANONICAL_STYLES:
        entry = desc.entries[style]
        obj[style] = {
            "description": entry.description,
            "history": entry.history,
            "where_to_find": entry.where_to_find,
        }
    return _canonical_dumps(obj)


def _canonical_dumps(obj: Mapping[str, Any]) -> bytes:
    """Apply the canonical ``json.dumps`` settings and append the
    trailing newline."""

    text = json.dumps(
        obj,
        ensure_ascii=False,
        separators=(",", ":"),
        indent=2,
    )
    return (text + "\n").encode("utf-8")


# --- Merge -------------------------------------------------------------------


def merge(
    tax: Taxonomy, desc: DescriptionDocument
) -> tuple[EducationRecord, ...]:
    """Combine taxonomy + description records into the merged
    ``EducationRecord`` tuple consumed by ``EducationService`` and
    ``AtlasService``.

    Output is taxonomy-ordered (i.e., ``CANONICAL_STYLES`` order). Both
    inputs are expected to have already been validated by
    ``parse_taxonomy``/``parse_descriptions``; if either is missing a
    canonical style this function raises ``KeyError`` rather than
    silently dropping it.
    """

    return tuple(
        EducationRecord(
            style=style,
            display_name=tax.entries[style].display_name,
            region=tax.entries[style].region,
            description=desc.entries[style].description,
            key_features=tax.entries[style].key_features,
            history=desc.entries[style].history,
            where_to_find=desc.entries[style].where_to_find,
            sample_photo_url=tax.entries[style].sample_photo_url,
        )
        for style in CANONICAL_STYLES
    )
