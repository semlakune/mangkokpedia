"""Pexels provider.

REST API di ``https://api.pexels.com/v1/search``. Butuh ``PEXELS_API_KEY``
dari https://www.pexels.com/api/ (gratis). Header: ``Authorization: <KEY>``.
Lisensi: Pexels License -- boleh komersial + modifikasi, attribution
opsional tapi disimpan.

Field response:
    * ``id`` -- int stabil.
    * ``src.large`` -- ~940x650, cukup untuk training. ``src.original``
      untuk raw.
    * ``photographer``, ``photographer_url``.
    * ``url`` -- halaman publik di pexels.com.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import httpx

from .base import Provider, ProviderItem, ProviderUnavailable


_API_URL = "https://api.pexels.com/v1/search"
_PAGE_SIZE = 80  # Pexels cap per_page = 80


class PexelsProvider:
    name = "pexels"

    def __init__(self, *, timeout: float = 30.0) -> None:
        api_key = os.environ.get("PEXELS_API_KEY", "").strip()
        if not api_key:
            raise ProviderUnavailable(
                "PEXELS_API_KEY env var kosong; provider pexels dilewati."
            )
        self._client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": api_key,
                "Accept": "application/json",
            },
        )

    def search(self, query: str, *, limit: int) -> Iterator[ProviderItem]:
        produced = 0
        page = 1
        while produced < limit:
            params = {
                "query": query,
                "per_page": min(_PAGE_SIZE, limit - produced),
                "page": page,
            }
            resp = self._client.get(_API_URL, params=params)
            if resp.status_code == 401:
                raise ProviderUnavailable(
                    "Pexels API mengembalikan 401 -- API key salah."
                )
            if resp.status_code == 429:
                break
            resp.raise_for_status()
            data = resp.json()

            photos = data.get("photos", []) or []
            if not photos:
                break

            for raw in photos:
                if produced >= limit:
                    break
                item = self._to_item(raw)
                if item is None:
                    continue
                yield item
                produced += 1

            next_page = data.get("next_page")
            if not next_page:
                break
            page += 1

    def _to_item(self, raw: dict) -> ProviderItem | None:
        provider_id = raw.get("id")
        src = raw.get("src") or {}
        download_url = src.get("large") or src.get("original")
        page_url = raw.get("url")
        photographer = raw.get("photographer") or "unknown"
        photographer_url = raw.get("photographer_url") or ""

        if not (provider_id and download_url and page_url):
            return None

        attribution_parts = [f"Photo by {photographer}"]
        if photographer_url:
            attribution_parts.append(f"({photographer_url})")
        attribution_parts.append("on Pexels — Pexels License")
        attribution = " ".join(attribution_parts)

        return ProviderItem(
            source="pexels",
            provider_id=str(provider_id),
            download_url=download_url,
            page_url=page_url,
            attribution=attribution,
            suggested_filename=f"pexels_{provider_id}.jpg",
            captured_at="",
        )

    def close(self) -> None:
        self._client.close()
