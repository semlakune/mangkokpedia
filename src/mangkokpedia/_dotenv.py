"""Minimal .env loader -- no external dependency.

Parses ``KEY=VALUE`` lines into ``os.environ`` without overriding values
that are already set. Walks up from the current working directory to
the filesystem root looking for ``.env`` so the loader works whether
the operator launches commands from the repo root or a subdir.

Format yang didukung:
    * Komentar baris (``#`` di awal trimmed line) dilewati.
    * ``export KEY=VALUE`` -- prefix ``export`` boleh ada.
    * Nilai bisa di-quote dengan ``"..."`` atau ``'...'``; quote akan
      di-strip. Quote dalam nilai harus di-escape pakai ``\\``.
    * Trailing inline comment setelah nilai unquoted (mis.
      ``KEY=value # comment``) di-strip.
    * Line tanpa ``=`` dilewati dengan diam (tidak fatal).

Yang tidak didukung (sengaja, supaya parser tetap kecil):
    * Variable expansion (``${OTHER_VAR}``) -- tetapkan langsung.
    * Multi-line value -- satu baris satu pair.
    * Heredoc / JSON value.

Untuk kasus advance gunakan ``python-dotenv``; di sini cukup loader
sederhana yang menutup case 90%.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ("load_dotenv", "find_dotenv")


def find_dotenv(start: Path | None = None, *, filename: str = ".env") -> Path | None:
    """Walk up dari ``start`` (default cwd) mencari ``filename``.

    Returns the path saat ditemukan, else ``None`` ketika sudah
    sampai filesystem root.
    """

    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        path = candidate / filename
        if path.is_file():
            return path
    return None


def load_dotenv(
    path: Path | None = None,
    *,
    override: bool = False,
) -> int:
    """Load ``KEY=VALUE`` pairs dari ``path`` ke ``os.environ``.

    Parameters
    ----------
    path:
        Path eksplisit ke .env. Bila ``None``, loader memanggil
        :func:`find_dotenv` dari cwd. Bila tidak ditemukan, loader
        tidak melakukan apa-apa.
    override:
        Bila ``True``, value yang sudah ada di ``os.environ`` akan
        ditimpa. Default ``False`` -- value shell tetap menang, ini
        cocok untuk skenario dev di mana operator sengaja override
        satu var ad-hoc.

    Returns
    -------
    Jumlah variable yang akhirnya ter-set di ``os.environ`` oleh
    loader (tidak termasuk yang skipped karena sudah ada).
    """

    target = path or find_dotenv()
    if target is None:
        return 0

    set_count = 0
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or not key[0].isalpha() and key[0] != "_":
            continue

        value = value.strip()
        value = _strip_quotes_and_inline_comment(value)

        if not override and key in os.environ:
            continue
        os.environ[key] = value
        set_count += 1

    return set_count


def _strip_quotes_and_inline_comment(value: str) -> str:
    """Apply quote-strip + inline-comment-strip aturan dalam docstring."""

    if not value:
        return ""

    # Quoted: keep what's inside the matching outer quote (no escape
    # processing beyond unescaping the quote char itself, biar simple).
    if (value[0] == '"' and value[-1] == '"' and len(value) >= 2) or (
        value[0] == "'" and value[-1] == "'" and len(value) >= 2
    ):
        quote = value[0]
        inner = value[1:-1]
        return inner.replace(f"\\{quote}", quote)

    # Unquoted: strip inline ``# comment`` if any.
    hash_idx = value.find("#")
    if hash_idx > 0 and value[hash_idx - 1].isspace():
        value = value[:hash_idx].rstrip()
    return value
