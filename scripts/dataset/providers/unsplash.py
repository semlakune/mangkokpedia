"""Unsplash provider.

REST API di ``https://api.unsplash.com/search/photos``. Butuh
``UNSPLASH_ACCESS_KEY`` dari https://unsplash.com/developers (gratis).
Lisensi: Unsplash License (boleh komersial + modifikasi, attribution
tidak wajib tapi diminta -- kita simpan tetap).

Per dokumen Unsplash, request harus pakai header
``Authorization: Client-ID <ACCESS_KEY>``. Field ``urls.regular`` (~1080
px) cukup untuk training image; pakai ``urls.full`` kalau perlu raw.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import httpx

from .base import Provider, ProviderItem, ProviderUnavailable


_API_URL = "https://api.unsplash.com/search/photos"
_PAGE_SIZE = 30  # Unsplash cap per_page = 30


class UnsplashProvider:
    name = "unsplash"

    def __init__(self, *, timeout: float = 30.0) -> None:
        access_key = os.environ.get("UNSPLASH_ACCESS_KEY", "").strip()
        if not access_key:
            raise ProviderUnavailable(
                "UNSPLASH_ACCESS_KEY env var kosong; provider unsplash dilewati."
            )
        self._client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Client-ID {access_key}",
                "Accept-Version": "v1",
            },
        )

    def search(self, query: str, *, limit: int) -> Iterator[ProviderItem]:
        produced = 0
        page = 1
        while produced < limit:
            params = {
                "query": query,
                "page": page,
                "per_page": min(_PAGE_SIZE, limit - produced),
                "content_filter": "high",  # exclude NSFW
            }
            resp = self._client.get(_API_URL, params=params)
            if resp.status_code == 401:
                raise ProviderUnavailable(
                    "Unsplash API mengembalikan 401 -- access key salah."
                )
            if resp.status_code == 403:
                # Rate-limited; stop, jangan bikin status worse.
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

            total_pages = int(data.get("total_pages") or 0)
            if total_pages and page >= total_pages:
                break
            page += 1

    def _to_item(self, raw: dict) -> ProviderItem | None:
        provider_id = raw.get("id")
        urls = raw.get("urls") or {}
        download_url = urls.get("regular") or urls.get("full")
        page_url = (raw.get("links") or {}).get("html")
        if not (provider_id and download_url and page_url):
            return None

        user = raw.get("user") or {}
        author_name = user.get("name") or "unknown"
        author_username = user.get("username") or ""

        attribution = (
            f"Photo by {author_name}"
            + (f" (@{author_username})" if author_username else "")
            + " on Unsplash — Unsplash License"
        )

        # Unsplash menyediakan ``created_at`` ISO 8601; ambil tanggalnya
        # saja agar konsisten dengan provider lain.
        captured_at = (raw.get("created_at") or "")[:10]

        return ProviderItem(
            source="unsplash",
            provider_id=str(provider_id),
            download_url=download_url,
            page_url=page_url,
            attribution=attribution,
            suggested_filename=f"unsplash_{provider_id}.jpg",
            captured_at=captured_at,
        )

    def close(self) -> None:
        self._client.close()
