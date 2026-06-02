"""Promote staging rows ke ``labels.csv`` setelah review manual.

Baca ``data/annotations/staging.csv``. Untuk setiap baris dengan
``class != ""``:

    1. Validasi via :func:`mangkokpedia.data.manifest.validate_row`.
    2. Pindahkan file dari ``data/staging/<provider>/<filename>`` ke
       ``data/raw/<class>/<filename>``.
    3. Update kolom ``filename`` ke path relatif baru
       (``<class>/<filename>``) dan append ke ``labels.csv``.
    4. Tandai baris staging sebagai promoted -- secara default kita
       hapus dari staging supaya tidak double-promote.

Operator yang ingin re-run review tinggal:
    * Set kolom ``class`` di staging
    * Jalankan ``promote.py``

Idempotent terhadap ``labels.csv``: kalau filename sudah ada di sana,
baris staging-nya tetap dipindahkan tapi append dilewati dengan log
warning.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from mangkokpedia._dotenv import load_dotenv

load_dotenv()

from mangkokpedia.data.manifest import (
    LabelsManifestRow,
    ManifestRowError,
    export_published_manifest,
    parse_manifest,
    validate_row,
)

from .staging import (
    DEFAULT_STAGING_CSV,
    DEFAULT_STAGING_DIR,
    StagingRow,
    read_staging,
    write_staging,
)


_DEFAULT_LABELS_CSV: Path = Path("data/annotations/labels.csv")
_DEFAULT_RAW_DIR: Path = Path("data/raw")

_logger = logging.getLogger("dataset.promote")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dataset.promote",
        description=(
            "Pindahkan baris staging berlabel ke labels.csv. Baris "
            "yang valid akan dihapus dari staging dan filenya dipindah "
            "ke data/raw/<class>/."
        ),
    )
    parser.add_argument(
        "--staging-csv",
        type=Path,
        default=DEFAULT_STAGING_CSV,
        help=f"Path staging CSV (default {DEFAULT_STAGING_CSV}).",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=DEFAULT_STAGING_DIR,
        help=f"Root direktori file staging (default {DEFAULT_STAGING_DIR}).",
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=_DEFAULT_LABELS_CSV,
        help=f"Path labels.csv (default {_DEFAULT_LABELS_CSV}).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=_DEFAULT_RAW_DIR,
        help=f"Root direktori data/raw (default {_DEFAULT_RAW_DIR}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Tunjukkan apa yang akan dipindahkan tanpa benar-benar memodifikasi.",
    )
    parser.add_argument(
        "--keep-staging",
        action="store_true",
        help=(
            "Jangan hapus baris yang sudah dipromote dari staging. "
            "Berguna untuk debugging."
        ),
    )
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _setup_logging(verbose=args.verbose)

    staging_rows = read_staging(args.staging_csv)
    if not staging_rows:
        print(f"Staging kosong di {args.staging_csv}; tidak ada yang dipindahkan.")
        return 0

    existing_labels: tuple[LabelsManifestRow, ...] = ()
    if args.labels_csv.exists():
        try:
            existing_labels = parse_manifest(args.labels_csv)
        except ManifestRowError as exc:
            print(f"labels.csv tidak valid: {exc}", file=sys.stderr)
            return 2
    existing_filenames = {row.filename for row in existing_labels}

    promoted: list[LabelsManifestRow] = []
    keep_in_staging: list[StagingRow] = []
    moved_files: list[tuple[Path, Path]] = []
    failed: list[tuple[StagingRow, str]] = []

    for srow in staging_rows:
        if srow.style.strip() == "":
            keep_in_staging.append(srow)
            continue

        try:
            label_row = _to_label_row(srow)
            validate_row(label_row)
        except (ManifestRowError, ValueError) as exc:
            failed.append((srow, str(exc)))
            keep_in_staging.append(srow)
            continue

        src = args.staging_dir / srow.source / srow.filename
        if not src.exists():
            failed.append((srow, f"file staging tidak ditemukan: {src}"))
            keep_in_staging.append(srow)
            continue

        dest_rel = Path(label_row.style) / src.name
        dest_abs = args.raw_dir / dest_rel
        if dest_abs.exists():
            failed.append((srow, f"file tujuan sudah ada: {dest_abs}"))
            keep_in_staging.append(srow)
            continue

        # Update filename ke path relatif untuk konsistensi dengan
        # convention "data/raw/<class>/<file>".
        promoted_row = LabelsManifestRow(
            filename=str(dest_rel),
            style=label_row.style,
            source=label_row.source,
            source_url=label_row.source_url,
            attribution=label_row.attribution,
            captured_at=label_row.captured_at,
            notes=label_row.notes,
        )
        if promoted_row.filename in existing_filenames:
            _logger.warning(
                "skip duplicate filename in labels.csv: %s", promoted_row.filename
            )
            # File sudah dilabeli sebelumnya; biarkan staging entry
            # tetap untuk operator audit.
            keep_in_staging.append(srow)
            continue

        promoted.append(promoted_row)
        moved_files.append((src, dest_abs))
        existing_filenames.add(promoted_row.filename)

    if args.dry_run:
        print(f"DRY RUN: akan promote {len(promoted)} baris.")
        for src, dest in moved_files:
            print(f"  move {src} -> {dest}")
        if failed:
            print()
            print(f"FAIL: {len(failed)} baris akan dilewati:")
            for srow, reason in failed:
                print(f"  - {srow.filename}: {reason}")
        return 0

    # Eksekusi: pindahkan file lalu tulis labels.csv.
    for src, dest in moved_files:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))

    if promoted:
        all_label_rows = (*existing_labels, *promoted)
        export_published_manifest(all_label_rows, args.labels_csv)

    if not args.keep_staging:
        write_staging(keep_in_staging, args.staging_csv)

    print(f"Promoted: {len(promoted)} baris ke {args.labels_csv}")
    print(f"Tetap di staging: {len(keep_in_staging)} baris")
    if failed:
        print(f"Gagal: {len(failed)} baris (lihat log)")
        for srow, reason in failed:
            _logger.warning("fail %s: %s", srow.filename, reason)
    return 0


def _to_label_row(srow: StagingRow) -> LabelsManifestRow:
    return LabelsManifestRow(
        filename=srow.filename,
        style=srow.style.strip(),
        source=srow.source,
        source_url=srow.source_url,
        attribution=srow.attribution,
        captured_at=srow.captured_at,
        notes=srow.notes,
    )


def _setup_logging(*, verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )


if __name__ == "__main__":
    sys.exit(main())
