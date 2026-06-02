"""Staging CSV — pre-review buffer untuk dataset builder.

Schema sama persis dengan ``Labels_Manifest`` (data/annotations/labels.csv)
plus satu kolom tambahan ``provider_id`` untuk dedup antar provider.
``class`` boleh kosong di staging (artinya: belum di-review). Semua kolom
lain wajib terisi karena builder hanya menulis baris yang sudah punya
URL + attribution dari API.

Setelah review manual (operator mengisi kolom ``class`` di CSV),
``promote.py`` membaca staging, memanggil ``manifest.validate_row`` dan
memindahkan baris valid ke ``labels.csv``.

Lokasi default:
    * Staging CSV : ``data/annotations/staging.csv``
    * Image bytes : ``data/staging/<provider>/<filename>``
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

__all__ = (
    "StagingRow",
    "STAGING_COLUMNS",
    "DEFAULT_STAGING_CSV",
    "DEFAULT_STAGING_DIR",
    "read_staging",
    "write_staging",
    "append_staging",
    "existing_provider_ids",
)


DEFAULT_STAGING_CSV: Path = Path("data/annotations/staging.csv")
DEFAULT_STAGING_DIR: Path = Path("data/staging")


# Kolom on-disk staging CSV. Field ``style`` di in-memory row tetap
# dipetakan ke kolom ``class`` agar konsisten dengan ``labels.csv`` dan
# memudahkan promotion.
STAGING_COLUMNS: tuple[str, ...] = (
    "filename",
    "class",
    "source",
    "source_url",
    "attribution",
    "captured_at",
    "notes",
    "provider_id",
)


@dataclass(frozen=True)
class StagingRow:
    """Satu baris staging.

    ``style`` boleh string kosong yang artinya "belum direview". Semua
    field lain wajib terisi oleh provider yang menulisnya.
    """

    filename: str
    style: str
    source: str
    source_url: str
    attribution: str
    captured_at: str
    notes: str
    provider_id: str

    @classmethod
    def unreviewed(
        cls,
        *,
        filename: str,
        source: str,
        source_url: str,
        attribution: str,
        captured_at: str = "",
        notes: str = "",
        provider_id: str,
    ) -> "StagingRow":
        """Bangun baris staging yang label-nya belum diisi.

        Builder menulis baris dengan ``style=""``; operator mengisi
        kolom ``class`` di CSV setelah review manual.
        """

        # ``captured_at`` boleh kosong; kalau diisi, validasi ringan
        # bahwa formatnya ISO 8601 supaya promotion tidak gagal.
        if captured_at != "":
            try:
                datetime.fromisoformat(captured_at)
            except ValueError as exc:
                raise ValueError(
                    f"captured_at must be empty or ISO 8601: {captured_at!r}"
                ) from exc
        return cls(
            filename=filename,
            style="",
            source=source,
            source_url=source_url,
            attribution=attribution,
            captured_at=captured_at,
            notes=notes,
            provider_id=provider_id,
        )


def read_staging(path: Path) -> tuple[StagingRow, ...]:
    """Baca staging CSV. Return tuple kosong kalau file tidak ada."""

    if not path.exists():
        return ()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        actual = list(reader.fieldnames or [])
        expected = list(STAGING_COLUMNS)
        if actual != expected:
            raise ValueError(
                f"{path}: header mismatch. expected {expected}, got {actual}"
            )
        rows: list[StagingRow] = []
        for raw in reader:
            rows.append(
                StagingRow(
                    filename=raw.get("filename") or "",
                    style=raw.get("class") or "",
                    source=raw.get("source") or "",
                    source_url=raw.get("source_url") or "",
                    attribution=raw.get("attribution") or "",
                    captured_at=raw.get("captured_at") or "",
                    notes=raw.get("notes") or "",
                    provider_id=raw.get("provider_id") or "",
                )
            )
    return tuple(rows)


def write_staging(rows: Iterable[StagingRow], path: Path) -> None:
    """Tulis seluruh staging CSV (overwrite)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(STAGING_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(_row_to_csv_dict(row))


def append_staging(new_rows: Iterable[StagingRow], path: Path) -> int:
    """Append baris baru ke staging, dedup pada (source, provider_id).

    Mengembalikan jumlah baris yang benar-benar di-append (tidak
    termasuk yang sudah ada).
    """

    existing = read_staging(path)
    seen_keys: set[tuple[str, str]] = {
        (r.source, r.provider_id) for r in existing
    }
    seen_filenames: set[str] = {r.filename for r in existing}

    appended: list[StagingRow] = []
    for row in new_rows:
        key = (row.source, row.provider_id)
        if key in seen_keys:
            continue
        if row.filename in seen_filenames:
            # Tabrakan filename antar provider sangat jarang, tapi
            # tetap di-skip supaya promotion tidak meng-overwrite file.
            continue
        seen_keys.add(key)
        seen_filenames.add(row.filename)
        appended.append(row)

    if not appended:
        return 0

    write_staging((*existing, *appended), path)
    return len(appended)


def existing_provider_ids(path: Path, source: str) -> frozenset[str]:
    """Kembalikan set ``provider_id`` yang sudah ada untuk ``source``.

    Builder pakai ini untuk skip download yang sudah dikoleksi di run
    sebelumnya, jadi pemanggilan berulang idempotent.
    """

    rows = read_staging(path)
    return frozenset(r.provider_id for r in rows if r.source == source)


def _row_to_csv_dict(row: StagingRow) -> dict[str, str]:
    return {
        "filename": row.filename,
        "class": row.style,
        "source": row.source,
        "source_url": row.source_url,
        "attribution": row.attribution,
        "captured_at": row.captured_at,
        "notes": row.notes,
        "provider_id": row.provider_id,
    }
