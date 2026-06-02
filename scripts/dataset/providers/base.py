"""Provider protocol — kontrak yang dipakai orchestrator.

Setiap provider mengembalikan stream :class:`ProviderItem`. Builder
bertanggung jawab download file ``download_url`` dan menulis baris
staging berdasarkan field-field di ``ProviderItem``.

Filosofi:
    * Provider tidak menulis ke disk dan tidak tahu staging CSV.
      Memudahkan unit-test dengan mock httpx.
    * Provider tidak retry secara aggressive. Builder yang melakukan
      retry/backoff di level orchestrator.
    * Provider raise :class:`ProviderUnavailable` kalau API key hilang
      atau endpoint mengembalikan 401/403 — orchestrator skip provider
      itu, lanjut ke provider berikutnya.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol


class ProviderUnavailable(Exception):
    """Raise saat provider tidak bisa dipakai (mis. API key kosong)."""


@dataclass(frozen=True)
class ProviderItem:
    """Satu hasil search dari provider, sudah kaya metadata.

    ``provider_id`` harus stabil per-provider dan unik (mis. ID gambar
    di sisi provider). Builder pakai ini untuk dedup lintas-run.
    """

    source: str  # "wikimedia" | "openverse" | "unsplash" | ...
    provider_id: str
    download_url: str  # URL yang akan di-download bytes-nya
    page_url: str  # URL halaman publik (untuk source_url manifest)
    attribution: str  # string atribusi siap-pakai, includes lisensi
    suggested_filename: str  # builder boleh override dgn slug provider
    captured_at: str = ""  # ISO 8601 kalau provider menyediakan, else ""


class Provider(Protocol):
    """Provider yang bisa di-iterate via search."""

    name: str

    def search(self, query: str, *, limit: int) -> Iterator[ProviderItem]:
        """Kembalikan iterator ProviderItem hasil search.

        ``limit`` adalah upper bound; provider boleh return kurang
        kalau halaman/quota habis.
        """
        ...
