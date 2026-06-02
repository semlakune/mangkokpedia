"""Pixabay provider.

REST API di ``https://pixabay.com/api/``. Butuh ``PIXABAY_API_KEY`` dari
https://pixabay.com/api/docs/ (gratis). API key dipassing sebagai query
param ``key``, bukan header.

Lisensi: Pixabay Content License (boleh komersial + modifikasi, no
attribution required tapi tetap disimpan).
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import httpx

from .base import Provider, ProviderItem, ProviderUnavailable


_API_URL = "https://pixabay.com/api/"
_PAGE_SIZE = 200  # Pixabay max per_page = 200


class PixabayProvider:
    name = "pixabay"

    def __init__(self, *, timeout: float = 30.0) -> None:
        api_key = os.environ.get("PIXABAY_API_KEY", "").strip()
        if not api_key:
            raise ProviderUnavailable(
                "PIXABAY_API_KEY env var kosong; provider pixabay dilewati."
            )
        self._api_key = api_key
        self._client = httpx.Client(
            timeout=timeout,
            headers={"Accept": "application/json"},
        )

    def search(self, query: str, *, limit: int) -> Iterator[ProviderItem]:
        produced = 0
        page = 1
        while produced < limit:
            params = {
                "key": self._api_key,
                "q": query,
                "image_type": "photo",
                "safesearch": "true",
                "per_page": min(_PAGE_SIZE, max(3, limit - produced)),
                "page": page,
            }
            resp = self._client.get(_API_URL, params=params)
            if resp.status_code in (400, 401, 403):
                raise ProviderUnavailable(
                    f"Pixabay API mengembalikan {resp.status_code} -- key salah / quota habis."
                )
            if resp.status_code == 429:
                break
            resp.raise_for_status()
            data = resp.json()

            hits = data.get("hits", []) or []
            if not hits:
                break

            for raw in hits:
                if produced >= limit:
                    break
                item = self._to_item(raw)
                if item is None:
                    continue
                yield item
                produced += 1

            total = int(data.get("totalHits") or 0)
            if produced >= total:
                break
            page += 1

    def _to_item(self, raw: dict) -> ProviderItem | None:
        provider_id = raw.get("id")
        # Pixabay tidak izinkan ``imageURL`` direct download tanpa
        # consent kecuali ``previewURL``/``webformatURL`` yang max 1280 px.
        # Untuk dataset training 224 px sudah lebih dari cukup.
        download_url = raw.get("largeImageURL") or raw.get("webformatURL")
        page_url = raw.get("pageURL")
        user = raw.get("user") or "unknown"
        if not (provider_id and download_url and page_url):
            return None

        attribution = (
            f"Photo by {user} on Pixabay — Pixabay Content License"
        )

        return ProviderItem(
            source="pixabay",
            provider_id=str(provider_id),
            download_url=download_url,
            page_url=page_url,
            attribution=attribution,
            suggested_filename=f"pixabay_{provider_id}.jpg",
            captured_at="",
        )

    def close(self) -> None:
        self._client.close()
