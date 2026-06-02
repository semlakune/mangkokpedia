"""Dataset_Curator annotator CLI — appends a single row to a
Labels_Manifest CSV after running it through the Requirement 9
validator.

Usage::

    python -m mangkokpedia.data.annotator \\
        --manifest data/annotations/labels.csv \\
        --filename bakso_001.jpg \\
        --class bakso \\
        --source personal \\
        [--source-url ...] \\
        [--attribution ...] \\
        [--captured-at 2024-01-15] \\
        [--notes ...]

On success the row is appended to the manifest and the script exits 0.
On any validation failure the script writes the
:class:`mangkokpedia.data.manifest.ManifestRowError` message to
``stderr`` and exits with a non-zero status. No partial write occurs:
the underlying writer rewrites the entire manifest atomically (modulo
the OS-level write semantics of the rewrite).

This module is offline tooling and is **not** imported by the runtime
API package.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mangkokpedia.data.collector import append_to_manifest, record_attribution
from mangkokpedia.data.manifest import ManifestRowError

__all__ = ("main", "build_parser")


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the annotator CLI.

    Defined as a separate function so tests can construct and exercise
    it without invoking ``sys.exit``.
    """

    parser = argparse.ArgumentParser(
        prog="python -m mangkokpedia.data.annotator",
        description=(
            "Append one validated row to a Labels_Manifest CSV. "
            "Refuses to write rows that violate Requirement 9."
        ),
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to the Labels_Manifest CSV (created if it does not exist).",
    )
    parser.add_argument(
        "--filename",
        required=True,
        help="Image filename relative to the dataset root.",
    )
    parser.add_argument(
        "--class",
        dest="style",
        required=True,
        help="Canonical Mie_Ayam_Style identifier (CSV column 'class').",
    )
    parser.add_argument(
        "--source",
        required=True,
        help=(
            "Image source: personal | wikimedia | unsplash | pexels | "
            "pixabay | instagram | survey | gmaps."
        ),
    )
    parser.add_argument(
        "--source-url",
        default="",
        help="Source URL (required when source is not 'personal').",
    )
    parser.add_argument(
        "--attribution",
        default="",
        help="Attribution string (required when source is not 'personal').",
    )
    parser.add_argument(
        "--captured-at",
        default="",
        help="ISO 8601 date or date-time (optional).",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Free-form notes (optional).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.

    Returns the process exit code so tests can call ``main(["..."])``
    without spawning a subprocess. Returns 0 on success, 2 on
    validation failure (matching the conventional "usage error" exit
    code).
    """

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        row = record_attribution(
            filename=args.filename,
            style=args.style,
            source=args.source,
            source_url=args.source_url,
            attribution=args.attribution,
            captured_at=args.captured_at,
            notes=args.notes,
        )
        append_to_manifest(row, args.manifest)
    except ManifestRowError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via CLI
    raise SystemExit(main())
