"""Labels_Manifest validator and exporter — the offline data-ethics
chokepoint that gates every dataset image against Requirement 9.

This module is the single source of truth for the on-disk shape of
``data/annotations/labels.csv`` and for the rules that decide whether a
row is publishable. It is consumed by the offline tooling
(``annotator.py``, ``splitter.py``, the trainer's data module) and is
*not* imported by the runtime API package — image attribution
metadata never appears on the request hot path.

Implementation notes
--------------------
* The CSV column ``class`` corresponds to the in-memory field ``style``
  on ``LabelsManifestRow``.  The on-disk header is fixed by
  Requirement 9.1; the in-memory rename avoids the Python keyword
  conflict.
* ``parse_manifest`` is strict and *fail-fast*: it stops at the first
  failing row so authoring errors are surfaced one at a time with a
  precise (filename, field, reason) triple, matching Requirements 9.2,
  9.3, 9.6, and 9.7.
* ``export_published_manifest`` writes the CSV only.  It never reads or
  writes image bytes anywhere, so by construction no image data for
  non-``personal`` sources can leak into the published artifact
  (Requirement 9.5).  ``source_url`` and ``attribution`` are preserved
  verbatim for every row, including non-``personal`` sources, satisfying
  Requirement 9.8.
* ``captured_at`` is modeled as ``str`` (``""`` means "no value")
  rather than ``str | None`` because CSV cells are always strings; this
  keeps the round-trip through ``parse_manifest``/``export_published_manifest``
  trivially identity-preserving.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from mangkokpedia.data.codec import CANONICAL_STYLES

__all__ = (
    "LabelsManifestRow",
    "ManifestRowError",
    "ALLOWED_SOURCES",
    "PERSONAL_SOURCE",
    "MANIFEST_COLUMNS",
    "parse_manifest",
    "validate_row",
    "export_published_manifest",
)


# --- Column and source vocabulary -------------------------------------------

# On-disk CSV header, in source order (Requirement 9.1). The exporter
# writes columns in this exact order; the parser requires the file's
# header to match exactly.
MANIFEST_COLUMNS: tuple[str, ...] = (
    "filename",
    "class",
    "source",
    "source_url",
    "attribution",
    "captured_at",
    "notes",
)

# The single source value that signals "this image was captured by us"
# and therefore does not require ``source_url``/``attribution``.
PERSONAL_SOURCE: str = "personal"

# The closed set of legal ``source`` values (Requirement 9.2).
#
# ``openverse`` is an extension added when the dataset builder under
# ``scripts/dataset/`` landed: Openverse is an aggregator of CC content
# (Wikimedia + Smithsonian + others) downloaded via official APIs with
# full attribution metadata captured into the manifest row.
ALLOWED_SOURCES: frozenset[str] = frozenset(
    {
        "personal",
        "wikimedia",
        "unsplash",
        "pexels",
        "pixabay",
        "instagram",
        "survey",
        "gmaps",
        "openverse",
    }
)

_CANONICAL_STYLE_SET: frozenset[str] = frozenset(CANONICAL_STYLES)


# --- Dataclass --------------------------------------------------------------


@dataclass(frozen=True)
class LabelsManifestRow:
    """One row of the Labels_Manifest, in memory.

    Field order mirrors :data:`MANIFEST_COLUMNS` so that the dataclass
    declaration and the CSV header are easy to keep in lockstep. The
    ``style`` attribute corresponds to the CSV column ``class`` (renamed
    in memory to avoid the Python keyword).
    """

    filename: str
    style: str  # CSV column "class"; one of CANONICAL_STYLES
    source: str  # one of ALLOWED_SOURCES
    source_url: str  # required iff source != PERSONAL_SOURCE
    attribution: str  # required iff source != PERSONAL_SOURCE
    captured_at: str  # "" or ISO 8601 date / date-time
    notes: str


# --- Errors -----------------------------------------------------------------


class ManifestRowError(Exception):
    """Raised when a manifest row violates a Requirement 9 invariant.

    Carries the offending ``filename``, the failing ``field`` (using the
    on-disk CSV column name so authoring tools can point at the right
    cell), and a human-readable ``reason``.
    """

    def __init__(self, filename: str, field: str, reason: str) -> None:
        self.filename = filename
        self.field = field
        self.reason = reason
        super().__init__(f"{filename}::{field}: {reason}")


# --- Validation -------------------------------------------------------------


def validate_row(row: LabelsManifestRow) -> None:
    """Validate a single :class:`LabelsManifestRow` against Requirement 9.

    Checks are applied in a fixed order so the first failure surfaces
    a deterministic ``ManifestRowError`` for a given input:

    1. ``source`` is in :data:`ALLOWED_SOURCES`              (Req 9.2)
    2. ``class`` is in :data:`mangkokpedia.data.codec.CANONICAL_STYLES`
                                                              (Req 9.6)
    3. If ``source != "personal"``, ``source_url`` is non-empty (Req 9.3)
    4. If ``source != "personal"``, ``attribution`` is non-empty (Req 9.3)
    5. ``captured_at`` is either ``""`` or ``datetime.fromisoformat``-able
                                                              (Req 9.7)

    Returns ``None`` on success and raises ``ManifestRowError`` on
    failure.  The function is total and side-effect free.
    """

    # 1. source vocabulary (Requirement 9.2).
    if row.source not in ALLOWED_SOURCES:
        raise ManifestRowError(
            row.filename,
            "source",
            f"invalid source value: {row.source!r}",
        )

    # 2. canonical class identifier (Requirement 9.6). Reported under
    # the on-disk column name "class" so authoring tools can locate the
    # offending cell.
    if row.style not in _CANONICAL_STYLE_SET:
        raise ManifestRowError(
            row.filename,
            "class",
            f"invalid class value: {row.style!r}",
        )

    # 3 & 4. attribution metadata required for non-personal sources
    # (Requirement 9.3). Checked in column order so the reported field
    # is deterministic when both are missing.
    if row.source != PERSONAL_SOURCE:
        if row.source_url == "":
            raise ManifestRowError(
                row.filename,
                "source_url",
                "required when source is not 'personal'",
            )
        if row.attribution == "":
            raise ManifestRowError(
                row.filename,
                "attribution",
                "required when source is not 'personal'",
            )

    # 5. captured_at: empty or ISO 8601 (Requirement 9.7).
    if row.captured_at != "":
        try:
            datetime.fromisoformat(row.captured_at)
        except ValueError as exc:
            raise ManifestRowError(
                row.filename,
                "captured_at",
                f"not a valid ISO 8601 date or date-time: {row.captured_at!r}",
            ) from exc


# --- Parse / export ---------------------------------------------------------


def parse_manifest(path: Path) -> tuple[LabelsManifestRow, ...]:
    """Parse the on-disk Labels_Manifest CSV at ``path``.

    The CSV is read with UTF-8 encoding using :class:`csv.DictReader`.
    The header is required to match :data:`MANIFEST_COLUMNS` exactly
    (Requirement 9.1). Each row is then constructed and validated via
    :func:`validate_row`; the function stops at the *first* failing row
    so authoring errors surface deterministically (Requirements 9.2,
    9.3, 9.6, 9.7).

    Returns the rows in source order on success. Raises
    :class:`ManifestRowError` on any failure; never returns a partial
    tuple.
    """

    file_path = str(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)

        actual_header = list(reader.fieldnames) if reader.fieldnames else []
        expected_header = list(MANIFEST_COLUMNS)
        if actual_header != expected_header:
            # Use the file path as the "filename" anchor so the operator
            # knows which file is malformed even though no per-row
            # filename is yet available.
            raise ManifestRowError(
                file_path,
                "header",
                f"expected columns {expected_header}, got {actual_header}",
            )

        rows: list[LabelsManifestRow] = []
        for raw in reader:
            # ``DictReader`` yields ``None`` for missing cells when the
            # row is shorter than the header; coerce to "" so downstream
            # code only ever sees strings.
            row = LabelsManifestRow(
                filename=raw.get("filename") or "",
                style=raw.get("class") or "",
                source=raw.get("source") or "",
                source_url=raw.get("source_url") or "",
                attribution=raw.get("attribution") or "",
                captured_at=raw.get("captured_at") or "",
                notes=raw.get("notes") or "",
            )
            validate_row(row)
            rows.append(row)

    return tuple(rows)


def export_published_manifest(
    rows: Iterable[LabelsManifestRow], dest: Path
) -> None:
    """Write the published Labels_Manifest CSV to ``dest``.

    Every input row is preserved verbatim, including ``source_url`` and
    ``attribution`` for non-``personal`` sources (Requirement 9.8). The
    output column order matches :data:`MANIFEST_COLUMNS`.

    This function never reads or writes image bytes anywhere. The
    "no image bytes for non-``personal`` sources" invariant
    (Requirement 9.5) is therefore satisfied by construction: there is
    no code path here that touches image binary data, so the published
    artifact contains only the CSV.

    The destination's parent directory is created if it does not exist.
    """

    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "filename": row.filename,
                    "class": row.style,
                    "source": row.source,
                    "source_url": row.source_url,
                    "attribution": row.attribution,
                    "captured_at": row.captured_at,
                    "notes": row.notes,
                }
            )
