"""Dataset builder orchestrator.

Search ke setiap provider yang aktif → download bytes → simpan ke
``data/staging/<provider>/`` → append baris ke ``data/annotations/staging.csv``
dengan ``class=""`` (perlu review manual).

Usage::

    uv run python -m scripts.dataset.build \\
        --query "mie ayam" --query "chicken noodle indonesia" \\
        --limit-per-provider 50 \\
        --provider wikimedia --provider openverse \\
        --provider unsplash --provider pexels --provider pixabay

Provider yang tidak punya API key akan dilewati dengan log warning,
bukan error. Idempotent: ``provider_id`` dilacak di staging CSV, jadi
re-run tidak akan double-download.

Setelah review manual (operator mengisi kolom ``class`` di staging.csv),
jalankan ``promote.py`` untuk memindahkan baris berlabel ke ``labels.csv``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import httpx

from mangkokpedia._dotenv import load_dotenv

# Auto-load .env sebelum provider import baca os.environ. Walk up dari
# cwd; tidak override env yang sudah di-set di shell.
load_dotenv()

from .providers import Provider, ProviderItem, ProviderUnavailable
from .providers.openverse import OpenverseProvider
from .providers.pexels import PexelsProvider
from .providers.pixabay import PixabayProvider
from .providers.unsplash import UnsplashProvider
from .providers.wikimedia import WikimediaProvider
from .staging import (
    DEFAULT_STAGING_CSV,
    DEFAULT_STAGING_DIR,
    StagingRow,
    append_staging,
    existing_provider_ids,
)


_PROVIDER_FACTORIES: dict[str, type[Provider]] = {
    "wikimedia": WikimediaProvider,
    "openverse": OpenverseProvider,
    "unsplash": UnsplashProvider,
    "pexels": PexelsProvider,
    "pixabay": PixabayProvider,
}

# Default provider list -- semua yang tidak butuh API key.
_DEFAULT_PROVIDERS: tuple[str, ...] = ("wikimedia", "openverse")

# Allowed image content-types saat download (filter sebelum simpan).
_ALLOWED_DOWNLOAD_MIME = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}

_USER_AGENT = (
    "MangkokpediaDatasetBuilder/0.1 (https://github.com/aji/mangkokpedia)"
)

_logger = logging.getLogger("dataset.build")


@dataclass(frozen=True)
class BuildStats:
    provider: str
    requested: int
    downloaded: int
    skipped_existing: int
    skipped_invalid: int
    failed: int


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dataset.build",
        description=(
            "Cari + download foto dari provider CC/free-license ke "
            "staging CSV. Label ditentukan manual setelah review."
        ),
    )
    parser.add_argument(
        "--query",
        action="append",
        required=True,
        help="Search query. Boleh diulang untuk multi-query.",
    )
    parser.add_argument(
        "--provider",
        action="append",
        choices=sorted(_PROVIDER_FACTORIES.keys()),
        help=(
            "Provider yang dipakai. Default: wikimedia + openverse. "
            "Boleh diulang."
        ),
    )
    parser.add_argument(
        "--limit-per-provider",
        type=int,
        default=30,
        help="Maksimum item per query per provider (default 30).",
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
        help=(
            f"Direktori untuk file gambar staging (default {DEFAULT_STAGING_DIR})."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Timeout HTTP per request (detik, default 30).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.5,
        help="Delay antar download per item (detik, default 0.5).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=8 * 1024 * 1024,
        help="Max ukuran file download (bytes, default 8 MiB).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Aktifkan log DEBUG.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _setup_logging(verbose=args.verbose)

    provider_names = tuple(args.provider) if args.provider else _DEFAULT_PROVIDERS
    queries: list[str] = args.query

    args.staging_csv.parent.mkdir(parents=True, exist_ok=True)
    args.staging_dir.mkdir(parents=True, exist_ok=True)

    download_client = httpx.Client(
        timeout=args.timeout,
        follow_redirects=True,
        headers={"User-Agent": _USER_AGENT},
    )

    overall_stats: list[BuildStats] = []
    try:
        for name in provider_names:
            provider = _instantiate_provider(name, timeout=args.timeout)
            if provider is None:
                continue

            for query in queries:
                stats = _run_one_search(
                    provider=provider,
                    query=query,
                    limit=args.limit_per_provider,
                    staging_csv=args.staging_csv,
                    staging_dir=args.staging_dir,
                    download_client=download_client,
                    max_bytes=args.max_bytes,
                    sleep=args.sleep,
                )
                overall_stats.append(stats)
                _logger.info(
                    "%s [%s]: requested=%d downloaded=%d "
                    "skipped_existing=%d skipped_invalid=%d failed=%d",
                    name,
                    query,
                    stats.requested,
                    stats.downloaded,
                    stats.skipped_existing,
                    stats.skipped_invalid,
                    stats.failed,
                )

            close = getattr(provider, "close", None)
            if callable(close):
                close()
    finally:
        download_client.close()

    _print_summary(overall_stats, args.staging_csv)
    return 0


def _instantiate_provider(name: str, *, timeout: float) -> Provider | None:
    """Construct provider; kembalikan ``None`` kalau tidak tersedia."""

    factory = _PROVIDER_FACTORIES[name]
    try:
        return factory(timeout=timeout)
    except ProviderUnavailable as exc:
        _logger.warning("provider %s di-skip: %s", name, exc)
        return None


def _run_one_search(
    *,
    provider: Provider,
    query: str,
    limit: int,
    staging_csv: Path,
    staging_dir: Path,
    download_client: httpx.Client,
    max_bytes: int,
    sleep: float,
) -> BuildStats:
    name = provider.name
    seen = existing_provider_ids(staging_csv, source=name)
    provider_dir = staging_dir / name
    provider_dir.mkdir(parents=True, exist_ok=True)

    requested = 0
    downloaded = 0
    skipped_existing = 0
    skipped_invalid = 0
    failed = 0
    new_rows: list[StagingRow] = []

    try:
        items: Iterable[ProviderItem] = provider.search(query, limit=limit)
    except httpx.HTTPError as exc:
        _logger.warning("%s search failed for %r: %s", name, query, exc)
        return BuildStats(name, 0, 0, 0, 0, 1)

    for item in items:
        requested += 1
        if item.provider_id in seen:
            skipped_existing += 1
            continue

        target_path = provider_dir / _safe_filename(item.suggested_filename)
        if target_path.exists():
            # File sudah ada (mis. dari run sebelumnya yang gagal write
            # CSV). Tetap append baris staging supaya state konsisten.
            row = _row_from_item(item, target_path.name)
            new_rows.append(row)
            seen = seen | {item.provider_id}
            continue

        ok = _download_one(
            url=item.download_url,
            dest=target_path,
            client=download_client,
            max_bytes=max_bytes,
        )
        if ok is None:
            failed += 1
            continue
        if ok is False:
            skipped_invalid += 1
            continue

        downloaded += 1
        row = _row_from_item(item, target_path.name)
        new_rows.append(row)
        seen = seen | {item.provider_id}

        if sleep > 0:
            time.sleep(sleep)

    if new_rows:
        appended = append_staging(new_rows, staging_csv)
        _logger.debug("%s [%s]: appended %d row(s) to staging", name, query, appended)

    return BuildStats(
        provider=name,
        requested=requested,
        downloaded=downloaded,
        skipped_existing=skipped_existing,
        skipped_invalid=skipped_invalid,
        failed=failed,
    )


def _row_from_item(item: ProviderItem, filename: str) -> StagingRow:
    return StagingRow.unreviewed(
        filename=filename,
        source=item.source,
        source_url=item.page_url,
        attribution=item.attribution,
        captured_at=item.captured_at,
        notes="",
        provider_id=item.provider_id,
    )


def _download_one(
    *,
    url: str,
    dest: Path,
    client: httpx.Client,
    max_bytes: int,
) -> bool | None:
    """Download URL ke ``dest``.

    Return:
        * True   -- sukses
        * False  -- skip (mime/size invalid)
        * None   -- error transport
    """

    try:
        with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                _logger.debug("download %s -> HTTP %d", url, resp.status_code)
                return None
            ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
            if ctype and ctype not in _ALLOWED_DOWNLOAD_MIME:
                _logger.debug("download %s -> mime %s skipped", url, ctype)
                return False
            content_length = resp.headers.get("content-length")
            if content_length and int(content_length) > max_bytes:
                _logger.debug(
                    "download %s -> content-length %s exceeds max %d",
                    url,
                    content_length,
                    max_bytes,
                )
                return False

            tmp = dest.with_suffix(dest.suffix + ".part")
            written = 0
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    written += len(chunk)
                    if written > max_bytes:
                        fh.close()
                        tmp.unlink(missing_ok=True)
                        _logger.debug(
                            "download %s -> exceeded max_bytes during stream",
                            url,
                        )
                        return False
                    fh.write(chunk)
            tmp.replace(dest)
            return True
    except httpx.HTTPError as exc:
        _logger.debug("download %s -> http error %s", url, exc)
        return None


def _safe_filename(name: str) -> str:
    """Sanitize filename: hilangkan path separator dan whitespace ekstrem.

    Tidak mengganti ekstensi; provider sudah menjamin ekstensi yang
    valid via ``suggested_filename``.
    """

    cleaned = name.replace("/", "_").replace("\\", "_").strip()
    if not cleaned:
        return "image.jpg"
    return cleaned[:200]


def _setup_logging(*, verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )


def _print_summary(stats: list[BuildStats], staging_csv: Path) -> None:
    total_downloaded = sum(s.downloaded for s in stats)
    total_skipped = sum(s.skipped_existing for s in stats)
    total_failed = sum(s.failed for s in stats)
    print()
    print("=" * 60)
    print(f"Selesai. Staging CSV: {staging_csv}")
    print(
        f"Total downloaded: {total_downloaded}  "
        f"skipped (sudah ada): {total_skipped}  failed: {total_failed}"
    )
    print()
    print("Langkah berikutnya:")
    print(f"  1. Buka {staging_csv} di editor / spreadsheet.")
    print("  2. Isi kolom 'class' untuk setiap baris yang valid mie ayam.")
    print("     Style id: bakso, bangka, ceker, jakarta_gerobak,")
    print("               pangsit, solo, wonogiri, yamin.")
    print("     Kosongkan / hapus baris untuk foto yang tidak relevan.")
    print("  3. Jalankan: uv run python -m scripts.dataset.promote")


if __name__ == "__main__":
    sys.exit(main())
