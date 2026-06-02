"""Openverse provider.

REST API publik di ``https://api.openverse.org/v1/images/``. Tanpa API
key untuk anonymous tier (rate limit lebih ketat tapi cukup untuk
dataset kecil). Openverse mengaggregasi Wikimedia, Flickr CC subset,
Smithsonian, dll -- jadi berisiko duplikat dengan WikimediaProvider.
Builder dedup pada ``provider_id`` per-source, jadi kalau item Openverse
adalah upstream Wikimedia file yang berbeda, dedup tidak akan kebawa
otomatis. Operator boleh skip Openverse kalau Wikimedia sudah cukup.

Field response yang kita konsumsi:
    * ``id`` -- UUID stabil (provider_id).
    * ``url`` -- direct image URL.
    * ``foreign_landing_url`` -- halaman publik upstream (page_url).
    * ``creator``, ``license``, ``license_url`` -- attribution.
    * ``mime_type`` -- filter ke image/jpeg|png|webp.
"""

from __future__ import annotations

from collections.abc import Iterator

import httpx

from .base import Provider, ProviderItem


_API_URL = "https://api.openverse.org/v1/images/"
_PAGE_SIZE = 50

_ALLOWED_MIME = frozenset({"image/jpeg", "image/png", "image/webp"})

_USER_AGENT = (
    "MangkokpediaDatasetBuilder/0.1 (https://github.com/aji/mangkokpedia)"
)


class OpenverseProvider:
    name = "openverse"

    def __init__(self, *, timeout: float = 30.0) -> None:
        self._client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
        )

    def search(self, query: str, *, limit: int) -> Iterator[ProviderItem]:
        produced = 0
        page = 1
        while produced < limit:
            params = {
                "q": query,
                "page": page,
                "page_size": min(_PAGE_SIZE, limit - produced),
                # Filter ke lisensi yang aman untuk redistribusi:
                # CC0 + by + by-sa + PDM. Tinggalkan NC/ND keluar.
                "license_type": "commercial,modification",
            }
            resp = self._client.get(_API_URL, params=params)
            if resp.status_code in (401, 403, 429):
                # Rate-limit / authentication issue. Stop early; biar
                # operator yang naikkan ke Pro tier kalau perlu volume.
                break
            resp.raise_for_status()
            data = resp.json()

            results = data.get("results", []) or []
            if not results:
                break

            for raw in results:
                if produced >= limit:
                    break
                item = self._to_item(raw)
                if item is None:
                    continue
                yield item
                produced += 1

            if data.get("page_count", page) <= page:
                break
            page += 1

    def _to_item(self, raw: dict) -> ProviderItem | None:
        url = raw.get("url")
        descurl = raw.get("foreign_landing_url")
        provider_id = raw.get("id")
        if not (url and descurl and provider_id):
            return None

        mime = raw.get("mime_type") or ""
        if mime and mime not in _ALLOWED_MIME:
            return None

        creator = raw.get("creator") or "unknown"
        license_name = raw.get("license") or "unknown"
        license_version = raw.get("license_version") or ""
        license_url = raw.get("license_url") or ""
        title = raw.get("title") or ""

        license_label = (
            f"{license_name.upper()} {license_version}".strip()
        )
        attribution_parts = []
        if title:
            attribution_parts.append(title)
        attribution_parts.append(f"by {creator}")
        attribution_parts.append(f"({license_label})")
        attribution = " ".join(attribution_parts)
        if license_url:
            attribution = f"{attribution} — {license_url}"

        suggested = f"openverse_{provider_id}.jpg"

        return ProviderItem(
            source="openverse",
            provider_id=str(provider_id),
            download_url=url,
            page_url=descurl,
            attribution=attribution,
            suggested_filename=suggested,
            captured_at="",
        )

    def close(self) -> None:
        self._client.close()
