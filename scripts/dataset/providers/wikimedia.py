"""Wikimedia Commons provider.

Menggunakan MediaWiki Action API publik di
``https://commons.wikimedia.org/w/api.php``. Tanpa API key. Sangat ramah
untuk dataset training karena lisensi mayoritas CC-BY / CC-BY-SA / PD
dan tersedia field ``ImageMetadata`` lengkap (artist, license, license
url) yang bisa langsung dipakai sebagai attribution string.

Strategi search:
    1. ``action=query&list=search&srnamespace=6`` -- search dalam
       namespace File:, ambil judul file.
    2. Per file batch (max 50 sekaligus): ``action=query&prop=imageinfo&
       iiprop=url|extmetadata|mime`` -- ambil URL asli + metadata.

Filter mime ke image/jpeg, image/png, image/webp untuk hindari SVG/PDF.
Skip file yang lisensinya tidak jelas (extmetadata.LicenseShortName
kosong) -- aman default.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx

from .base import Provider, ProviderItem


_API_URL = "https://commons.wikimedia.org/w/api.php"
_SEARCH_BATCH = 50  # MediaWiki cap per request

_ALLOWED_MIME = frozenset({"image/jpeg", "image/png", "image/webp"})

# User-Agent wajib untuk MediaWiki API. Format direkomendasikan:
# <Tool>/<version> (<contact>) <library>/<version>
_USER_AGENT = (
    "MangkokpediaDatasetBuilder/0.1 "
    "(https://github.com/aji/mangkokpedia; dataset-builder) "
    "httpx/0.x"
)


class WikimediaProvider:
    name = "wikimedia"

    def __init__(self, *, timeout: float = 30.0) -> None:
        self._client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
        )

    def search(self, query: str, *, limit: int) -> Iterator[ProviderItem]:
        """Iterator atas hasil search MediaWiki untuk ``query``.

        Berhenti saat sudah mengeluarkan ``limit`` item ATAU API tidak
        mengembalikan ``continue`` token lagi.
        """

        produced = 0
        sroffset: int | None = 0

        while produced < limit and sroffset is not None:
            srlimit = min(_SEARCH_BATCH, limit - produced)
            params = {
                "action": "query",
                "format": "json",
                "list": "search",
                "srsearch": query,
                "srnamespace": 6,  # File: namespace
                "srlimit": srlimit,
                "sroffset": sroffset,
                "srprop": "snippet",
            }
            resp = self._client.get(_API_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

            results = data.get("query", {}).get("search", []) or []
            if not results:
                break

            titles = [r["title"] for r in results]
            for item in self._fetch_imageinfo(titles):
                if produced >= limit:
                    break
                yield item
                produced += 1

            cont = data.get("continue", {})
            if "sroffset" in cont:
                sroffset = int(cont["sroffset"])
            else:
                sroffset = None

    def _fetch_imageinfo(
        self, titles: list[str]
    ) -> Iterator[ProviderItem]:
        """Ambil URL + extmetadata untuk batch judul File:."""

        if not titles:
            return

        params = {
            "action": "query",
            "format": "json",
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime",
            "titles": "|".join(titles),
        }
        resp = self._client.get(_API_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

        pages = data.get("query", {}).get("pages", {}) or {}
        for page in pages.values():
            iinfo = (page.get("imageinfo") or [None])[0]
            if iinfo is None:
                continue

            mime = iinfo.get("mime", "")
            if mime not in _ALLOWED_MIME:
                continue

            url = iinfo.get("url")
            descurl = iinfo.get("descriptionurl")
            if not url or not descurl:
                continue

            extmeta = iinfo.get("extmetadata", {}) or {}
            license_short = _meta_value(extmeta.get("LicenseShortName"))
            license_url = _meta_value(extmeta.get("LicenseUrl"))
            artist = _strip_html(_meta_value(extmeta.get("Artist")))

            # Skip kalau tidak ada license info -- aman default.
            if not license_short:
                continue

            attribution = self._build_attribution(
                title=page.get("title", ""),
                artist=artist,
                license_short=license_short,
                license_url=license_url,
            )
            captured_at = self._extract_capture_date(extmeta)

            # provider_id -- pageid stabil cross-run.
            provider_id = str(page.get("pageid") or url)
            suggested = _filename_from_url(url)

            yield ProviderItem(
                source="wikimedia",
                provider_id=provider_id,
                download_url=url,
                page_url=descurl,
                attribution=attribution,
                suggested_filename=suggested,
                captured_at=captured_at,
            )

    @staticmethod
    def _build_attribution(
        *, title: str, artist: str, license_short: str, license_url: str
    ) -> str:
        # Format: "<Title> by <Artist> (<License>) — <license_url>"
        parts: list[str] = []
        if title:
            parts.append(title)
        if artist:
            parts.append(f"by {artist}")
        parts.append(f"({license_short})")
        attribution = " ".join(parts)
        if license_url:
            attribution = f"{attribution} — {license_url}"
        return attribution

    @staticmethod
    def _extract_capture_date(extmeta: dict[str, Any]) -> str:
        """Ekstrak DateTimeOriginal kalau valid ISO 8601-ish."""

        raw = _meta_value(extmeta.get("DateTimeOriginal"))
        if not raw:
            return ""
        # Wikimedia kadang kasih "YYYY-MM-DD HH:MM:SS" atau cuma
        # "YYYY-MM-DD". Normalisasi ke YYYY-MM-DD saja kalau ada
        # kemungkinan invalid; kalau gagal, kembalikan "".
        cleaned = raw.split(" ")[0].strip()
        if len(cleaned) >= 10 and cleaned[4] == "-" and cleaned[7] == "-":
            return cleaned[:10]
        return ""

    def close(self) -> None:
        self._client.close()


def _meta_value(field: Any) -> str:
    """Extract `value` dari struktur extmetadata Wikimedia."""

    if isinstance(field, dict):
        value = field.get("value")
        if isinstance(value, str):
            return value
    return ""


def _strip_html(text: str) -> str:
    """Hilangkan tag HTML sederhana dari atribusi (artist field)."""

    import re

    return re.sub(r"<[^>]+>", "", text).strip()


def _filename_from_url(url: str) -> str:
    """Ambil nama file terakhir dari URL untuk dijadikan suggested filename."""

    from urllib.parse import unquote, urlparse

    path = urlparse(url).path
    name = path.rsplit("/", 1)[-1]
    return unquote(name) or "wikimedia.jpg"

