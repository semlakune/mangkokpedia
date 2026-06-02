"""Dataset_Curator collector — pure metadata helpers for recording
attribution information about images that have already been downloaded
into ``data/raw/``.

This module is **not** a scraper. It does not fetch URLs, list remote
listings, or otherwise reach the network. Its sole job is to convert a
caller-supplied ``(filename, style, source, source_url, attribution,
captured_at, notes)`` tuple into a validated
:class:`mangkokpedia.data.manifest.LabelsManifestRow` and append that
row to a Labels_Manifest CSV on disk.

It is consumed by ad-hoc data ingestion notebooks and by
:mod:`mangkokpedia.data.annotator`. It lives in the offline pipeline
and is never imported by the runtime API package.

Implementation notes
--------------------
* :func:`record_attribution` constructs a ``LabelsManifestRow`` and
  validates it via :func:`mangkokpedia.data.manifest.validate_row`
  before returning. Invalid input raises ``ManifestRowError`` and the
  caller gets no partial object.
* :func:`append_to_manifest` round-trips the existing CSV through
  :func:`parse_manifest` (which re-validates every row) and rewrites
  the file via :func:`export_published_manifest`. This guarantees that
  appending one row never corrupts the existing manifest, and that the
  on-disk header and column order remain canonical.
* When the destination CSV does not yet exist, the function treats the
  starting state as an empty manifest. The destination's parent
  directory is created on demand by ``export_published_manifest``.
"""

from __future__ import annotations

from pathlib import Path

from mangkokpedia.data.manifest import (
    LabelsManifestRow,
    export_published_manifest,
    parse_manifest,
    validate_row,
)

__all__ = (
    "record_attribution",
    "append_to_manifest",
)


def record_attribution(
    *,
    filename: str,
    style: str,
    source: str,
    source_url: str = "",
    attribution: str = "",
    captured_at: str = "",
    notes: str = "",
) -> LabelsManifestRow:
    """Build and validate a :class:`LabelsManifestRow` for an image
    that has already been downloaded into the dataset workspace.

    All Requirement 9 invariants are enforced via
    :func:`validate_row`. On failure, ``ManifestRowError`` is raised
    and no row is returned.

    Parameters mirror the on-disk Labels_Manifest columns; see
    :data:`mangkokpedia.data.manifest.MANIFEST_COLUMNS`. ``style``
    corresponds to the CSV column ``class``.
    """

    row = LabelsManifestRow(
        filename=filename,
        style=style,
        source=source,
        source_url=source_url,
        attribution=attribution,
        captured_at=captured_at,
        notes=notes,
    )
    validate_row(row)
    return row


def append_to_manifest(row: LabelsManifestRow, manifest_path: Path) -> None:
    """Append ``row`` to the Labels_Manifest CSV at ``manifest_path``.

    If the file does not exist, a new manifest is created with the
    canonical header. If it exists, every existing row is re-parsed
    and re-validated before the new row is appended; this ensures the
    file is never partially rewritten with a stale header or with a
    row that has since become invalid.

    The new ``row`` itself is re-validated via :func:`validate_row`
    before being persisted, so callers that bypass
    :func:`record_attribution` still get the Requirement 9 guarantees.
    """

    validate_row(row)

    if manifest_path.exists():
        existing = parse_manifest(manifest_path)
    else:
        existing = ()

    export_published_manifest((*existing, row), manifest_path)
