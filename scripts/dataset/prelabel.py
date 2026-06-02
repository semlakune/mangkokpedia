"""Text-only pre-labeler untuk staging.csv.

Pekerjaan tiga lapis tanpa pernah membuka file gambar:

    1. **Drop noise** -- baris yang dari nama file / URL / attribution-nya
       jelas BUKAN mie ayam (bread, mooncake, helicopter, mid-autumn-festival,
       ayam-cemani-rooster, dll). Baris di-tag ``__DROP__`` di kolom ``notes``
       supaya operator bisa filter cepat di spreadsheet.
    2. **Auto-label high-confidence** -- baris yang nama file / title-nya
       eksplisit menyebut style regional (Wonogiri, Solo, Bangka, Yamin,
       Pangsit, Ceker, Bakso, Jakarta gerobak). Kolom ``class`` diisi.
    3. **Sisanya tetap kosong** -- ambiguous middle yang masih perlu
       mata manusia. Kolom ``class`` dibiarkan kosong.

Idempoten: re-run hanya menyentuh baris dengan ``class`` masih kosong dan
``notes`` belum ditandai ``__DROP__``. Operator boleh override hasil
otomatis dengan mengedit langsung CSV; pre-labeler tidak akan menimpa.

Usage::

    uv run python -m scripts.dataset.prelabel
    uv run python -m scripts.dataset.prelabel --dry-run

Hasil text-summary diprint ke stderr supaya operator tahu berapa baris
yang ter-labeled, ter-drop, dan tetap ambigu.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from .staging import (
    DEFAULT_STAGING_CSV,
    StagingRow,
    read_staging,
    write_staging,
)


# Tag yang ditulis di kolom ``notes`` untuk baris noise; promote.py
# tidak akan menyentuh baris yang masih ``__DROP__`` karena kolom
# ``class`` dibiarkan kosong (dan promote skip kosong).
DROP_TAG = "__DROP__"

# Tag tambahan saat pre-labeler yakin baris adalah mie ayam tapi tidak
# bisa identifikasi style regional. Kolom ``class`` tetap kosong.
PROBABLY_MIE_AYAM_TAG = "__PROBABLY_MIE_AYAM__"


# ---------------------------------------------------------------------------
# Noise filter
# ---------------------------------------------------------------------------
#
# Kata-kata yang muncul di filename/URL/attribution menandakan baris ini
# JELAS bukan mie ayam (terlepas dari kemunculan kata "ayam" atau "mie"
# secara umum). Pattern di-cek case-insensitive dan dengan word-boundary
# longgar (separator: _, -, /, spasi, period).

_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        # Pixabay terkenal noise
        r"\bayam[-_ ]cemani\b",
        r"\bayam[-_ ]geprek\b",
        r"\brooster\b",
        r"\bcemani\b",
        r"\bmooncake\b",
        r"\bmid[-_ ]autumn\b",
        r"\bmid[-_ ]august\b",
        r"\bhelicopter\b",
        r"\bagricultural\b",
        r"\btractor\b",
        r"\bbread\b",
        r"\bbaker\b",
        r"\bbaguette\b",
        r"\bbakery\b",
        r"\btoast\b",
        r"\bsandwich\b",
        r"\blamb[-_ ]chop\b",
        r"\bblueberr",
        r"\bcheese[-_ ]plat",
        r"\bbeach\b",
        r"\bsunrise\b",
        r"\bsunset\b",
        r"\bocean\b",
        r"\bjetty\b",
        r"\bpier\b",
        r"\bsheet[-_ ]music\b",
        r"\bnotes-sheet\b",
        r"\bspeedometer\b",
        r"\bdashboard\b",
        r"\bwaterfall\b",
        r"\bkumano[-_ ]kodo\b",
        r"\bsri[-_ ]lanka\b",
        r"\bindian[-_ ]wedding\b",
        r"\bindian[-_ ]food\b",
        r"\bnaples\b",
        r"\bsocks\b",
        r"\bmeditat",
        r"\bkenya\b",
        r"\btractor\b",
        r"\bblades\b",
        r"\baerodrome\b",
        r"\bmie[-_ ]prefecture\b",  # Pixabay query "mie" matches Mie, Japan
        r"\bcorn[-_ ]bread\b",
        r"\bsweet[-_ ]potato\b",
        r"\btaro\b",
        # Generic non-food shapes
        r"\bDe[-_ ]Soto\b",  # vintage car
        r"\bdiplomat\b",
        r"\bcoupe\b",
        r"\bsedan\b",
        r"\bpenitenciario\b",
        # Other Indonesian dishes that are NOT mie ayam
        r"\bsoto[-_ ]ayam\b",
        r"\bsoto[-_ ]kediri\b",
        r"\bsoto[-_ ]ambengan\b",
        r"\bsoto[-_ ]kulit\b",
        r"\bsoto[-_ ]ceker\b",  # ceker but as soto, not mie ayam
        r"\bbubur[-_ ]ayam\b",
        r"\bayam[-_ ]penyet\b",
        r"\bayam[-_ ]goreng\b",
        r"\bsate[-_ ]ayam\b",
        r"\bnasi[-_ ]ayam\b",
        r"\bnasi[-_ ]campur\b",
        r"\brest[-_ ]area\b",
        r"\bmie[-_ ]goreng\b",  # mie goreng (fried), not mie ayam
        r"\bmie[-_ ]sedaap\b",  # instant noodle product
        r"\bmie[-_ ]instant\b",
        r"\binstant[-_ ]noodle\b",
        r"\bindomie\b",
        r"\bshirataki\b",
        r"\bramen\b",
        r"\bwonton[-_ ]noodle\b",  # wonton soup, not mie ayam
        r"\bhot[-_ ]dry[-_ ]noodle\b",  # Wuhan re gan mian
        r"\bkwetiau\b",
        r"\bchicken[-_ ]noodle[-_ ]soup\b",  # mostly western/canned brand
        r"\btim[-_ ]hortons\b",
        r"\bbangkok\b",
        r"\bstir[-_ ]fr",
        r"\bstir-fr",  # any "stir-fried" / "stir fry" variant
        r"\bcabai[-_ ]garam\b",  # bakmi cah cabe garam
        r"\bcah[-_ ]cabe\b",
        r"\bcapcay\b",
        r"\bmi[-_ ]bayam\b",  # mi bayam (spinach noodle)
        r"\bmi[-_ ]pitik\b",  # different javanese noodle dish
        r"\bmie[-_ ]koclok\b",  # cirebon dish, not mie ayam
        r"\bmie[-_ ]jebew\b",
        r"\bbalinese[-_ ]food\b",
        r"\bjavanese[-_ ]script\b",
        r"\boverhead[-_ ]view\b",  # generic
        r"\bnoodle[-_ ]package\b",  # complete-noodle-package = product photo
        r"\bzim-made\b",
        r"\bvegetable[-_ ]noodle\b",
        r"\bsweet[-_ ]potato[-_ ]noodle\b",
        r"\bpan[-_ ]fry\b",
        # Pexels/Unsplash street/scene that aren't dishes
        r"\bstreet[-_ ]vendor\b",
        r"\bstreet[-_ ]food[-_ ]cart\b",
        r"\bbusy[-_ ]street\b",
        r"\bvendors\b",
        r"\bjakarta[-_ ]street\b",
        r"\bcart[-_ ]in\b",
        r"\bumbrella\b",
        r"\bstore[-_ ]with\b",
        r"\bperson[-_ ]frying\b",
        r"\bperson[-_ ]holding\b",
        r"\bperson[-_ ]enjoying\b",
        r"\bperson[-_ ]in[-_ ]gray\b",
    )
)


# ---------------------------------------------------------------------------
# Style label patterns (high-confidence auto-label)
# ---------------------------------------------------------------------------
#
# Tuple of (regex, style_id). Pertama-match-pertama-menang. Cek
# case-insensitive di filename + page URL slug + attribution title.
# Pattern dipilih konservatif: hanya kalau kata kunci style hadir
# sebagai term yang berdiri sendiri dan tidak ambigu.

_STYLE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Wonogiri -- jarang banget jadi kalau ada hampir pasti benar
    (re.compile(r"\bwonogiri[-_ ]?style\b", re.IGNORECASE), "wonogiri"),
    (re.compile(r"\bmie[-_ ]?ayam[-_ ]?wonogiri\b", re.IGNORECASE), "wonogiri"),
    (re.compile(r"\bmi[-_ ]?ayam[-_ ]?wonogiri\b", re.IGNORECASE), "wonogiri"),
    (re.compile(r"\bwonogiri\b", re.IGNORECASE), "wonogiri"),

    # Bangka
    (re.compile(r"\bmie[-_ ]?ayam[-_ ]?bangka\b", re.IGNORECASE), "bangka"),
    (re.compile(r"\bmi[-_ ]?ayam[-_ ]?bangka\b", re.IGNORECASE), "bangka"),
    (re.compile(r"\bmi[-_ ]?bangka\b", re.IGNORECASE), "bangka"),
    (re.compile(r"\bayam[-_ ]?bangka\b", re.IGNORECASE), "bangka"),

    # Solo (cek setelah noise yang menyebut "Solo" sebagai nama tempat lain
    # sudah di-drop)
    (re.compile(r"\bmie[-_ ]?ayam[-_ ]?khas[-_ ]?solo\b", re.IGNORECASE), "solo"),
    (re.compile(r"\bmie[-_ ]?ayam[-_ ]?solo\b", re.IGNORECASE), "solo"),
    (re.compile(r"\bmi[-_ ]?ayam[-_ ]?solo\b", re.IGNORECASE), "solo"),
    (re.compile(r"\bkhas[-_ ]?solo\b", re.IGNORECASE), "solo"),
    (re.compile(r"\bsolo[-_ ]?style\b", re.IGNORECASE), "solo"),

    # Yamin
    (re.compile(r"\bmie[-_ ]?yamien?\b", re.IGNORECASE), "yamin"),
    (re.compile(r"\bmi[-_ ]?yamien?\b", re.IGNORECASE), "yamin"),
    (re.compile(r"\byamin[-_ ]?manis\b", re.IGNORECASE), "yamin"),
    (re.compile(r"\byamien?\b", re.IGNORECASE), "yamin"),

    # Jakarta gerobak (ayam kampung style)
    (
        re.compile(r"\bjakarta[-_ ]?ayam[-_ ]?kampung\b", re.IGNORECASE),
        "jakarta_gerobak",
    ),
    (re.compile(r"\bjakarta[-_ ]?gerobak\b", re.IGNORECASE), "jakarta_gerobak"),
    (re.compile(r"\bgerobak[-_ ]?jakarta\b", re.IGNORECASE), "jakarta_gerobak"),

    # Pangsit (cek SEBELUM bakso supaya combo "ayam pangsit bakso"
    # ditandai pangsit -- pangsit lebih karakteristik visual)
    (re.compile(r"\bayam[-_ ]?pangsit\b", re.IGNORECASE), "pangsit"),
    (re.compile(r"\bmi[-_ ]?ayam[-_ ]?pangsit\b", re.IGNORECASE), "pangsit"),
    (re.compile(r"\bmie[-_ ]?ayam[-_ ]?pangsit\b", re.IGNORECASE), "pangsit"),
    (re.compile(r"\bmi[-_ ]?pangsit\b", re.IGNORECASE), "pangsit"),
    (re.compile(r"\bmie[-_ ]?pangsit\b", re.IGNORECASE), "pangsit"),
    (re.compile(r"\bpangsit\b", re.IGNORECASE), "pangsit"),

    # Ceker (cek SEBELUM bakso untuk kasus "ayam bakso ceker")
    (re.compile(r"\bayam[-_ ]?ceker\b", re.IGNORECASE), "ceker"),
    (re.compile(r"\bceker[-_ ]?ayam\b", re.IGNORECASE), "ceker"),
    (re.compile(r"\bmi[-_ ]?ayam[-_ ]?ceker\b", re.IGNORECASE), "ceker"),
    (re.compile(r"\bmie[-_ ]?ayam[-_ ]?ceker\b", re.IGNORECASE), "ceker"),

    # Bakso (paling umum, terakhir dievaluasi)
    (re.compile(r"\bayam[-_ ]?bakso\b", re.IGNORECASE), "bakso"),
    (re.compile(r"\bbakso[-_ ]?ayam\b", re.IGNORECASE), "bakso"),
    (re.compile(r"\bmi[-_ ]?ayam[-_ ]?bakso\b", re.IGNORECASE), "bakso"),
    (re.compile(r"\bmie[-_ ]?ayam[-_ ]?bakso\b", re.IGNORECASE), "bakso"),
    (re.compile(r"\bmie[-_ ]?ayam[-_ ]?ekstra[-_ ]?telur[-_ ]?bakso\b", re.IGNORECASE), "bakso"),
)


# Pattern yang menandakan baris ini SEPERTINYA mie ayam (untuk tag
# __PROBABLY_MIE_AYAM__ di sisa ambigu). Konservatif.
_MIE_AYAM_HINTS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bmie[-_ ]?ayam\b",
        r"\bmi[-_ ]?ayam\b",
        r"\bbakmi[-_ ]?ayam\b",
        r"\bbakmie[-_ ]?ayam\b",
        r"\bbakmi[-_ ]?bakso\b",
    )
)


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------


def _haystack(row: StagingRow) -> str:
    """Gabung field text yang relevan untuk dicocokkan dengan pola.

    Fokus ke filename, source_url, dan attribution. notes diabaikan
    karena pre-labeler menulis tag ke notes -- termasuk-nya akan bikin
    re-run mendeteksi tag itu sebagai "noise".

    Separator file/URL (``_``, ``-``, ``.``, ``/``) dinormalisasi jadi
    spasi sehingga regex ``\\b`` bekerja sebagaimana mestinya. Tanpa
    normalisasi, ``\\bmi\\b`` di ``Mi_Ayam`` tidak match karena
    underscore termasuk word-char di Python regex.
    """

    raw = " ".join((row.filename, row.source_url, row.attribution))
    return re.sub(r"[_\-./]+", " ", raw)


def _matches_any(haystack: str, patterns: Iterable[re.Pattern[str]]) -> bool:
    return any(p.search(haystack) for p in patterns)


def _detect_style(haystack: str) -> str | None:
    for pattern, style in _STYLE_PATTERNS:
        if pattern.search(haystack):
            return style
    return None


def _has_mie_ayam_hint(haystack: str) -> bool:
    return _matches_any(haystack, _MIE_AYAM_HINTS)


def _is_already_processed(row: StagingRow) -> bool:
    """Skip baris yang sudah disentuh: ada class, atau notes-nya tagged."""

    if row.style.strip():
        return True
    if DROP_TAG in row.notes:
        return True
    if PROBABLY_MIE_AYAM_TAG in row.notes:
        return True
    return False


def _classify_row(row: StagingRow) -> tuple[str, str]:
    """Return (new_style, new_notes) untuk satu baris.

    Kalau baris sudah pernah diproses, kembalikan apa adanya.
    """

    if _is_already_processed(row):
        return row.style, row.notes

    haystack = _haystack(row)

    # Lapis 1: noise.
    if _matches_any(haystack, _NOISE_PATTERNS):
        return "", _append_note(row.notes, DROP_TAG)

    # Lapis 2: high-confidence style label.
    style = _detect_style(haystack)
    if style is not None:
        return style, row.notes

    # Lapis 3: hint mie ayam eksplisit.
    if _has_mie_ayam_hint(haystack):
        return "", _append_note(row.notes, PROBABLY_MIE_AYAM_TAG)

    # Lapis 4: keputusan default per-source.
    #
    # Wikimedia: search di MediaWiki Action API memang strict; kalau
    # tidak ada kata "mie ayam" di filename + attribution, hampir
    # pasti tidak relevan -> drop.
    #
    # Unsplash/Pexels: stock photo curated, search engine internal-nya
    # decent. Mayoritas hasil yang lolos adalah noodle bowl beneran
    # (walaupun bukan mie ayam regional Indonesia). Default tag
    # PROBABLY supaya operator review visual.
    #
    # Pixabay: notoriously fuzzy. Default drop kalau tidak ada hint;
    # noise-nya sudah banyak tertangkap di lapis 1 tapi tetap aman
    # untuk default-drop.
    #
    # Openverse: meta-aggregator, lisensi sudah filtered. Default
    # PROBABLY karena bisa jadi upstream Wikimedia yang nama-nya
    # bukan "mie ayam" tapi tetap valid (mis. "Pork and chicken
    # noodles, Surya 88, Yogyakarta").
    if row.source in ("unsplash", "pexels", "openverse"):
        return "", _append_note(row.notes, PROBABLY_MIE_AYAM_TAG)
    return "", _append_note(row.notes, DROP_TAG)


def _append_note(existing: str, tag: str) -> str:
    if not existing:
        return tag
    if tag in existing:
        return existing
    return f"{existing} {tag}"


def _summarize(stats: Counter[str]) -> str:
    total = sum(stats.values())
    lines = [f"Total: {total}"]
    for key in (
        "labeled",
        "drop",
        "probably_mie_ayam",
        "untouched_already_labeled",
        "untouched_already_tagged",
    ):
        count = stats.get(key, 0)
        if count:
            lines.append(f"  {key}: {count}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dataset.prelabel",
        description=(
            "Text-only pre-labeler: drop noise, auto-label high-confidence, "
            "tag sisa ambigu untuk review manual. Idempoten."
        ),
    )
    parser.add_argument(
        "--staging-csv",
        type=Path,
        default=DEFAULT_STAGING_CSV,
        help=f"Path staging CSV (default {DEFAULT_STAGING_CSV}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print summary tanpa menulis ulang CSV.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    rows = read_staging(args.staging_csv)
    if not rows:
        print(f"Staging kosong di {args.staging_csv}; tidak ada yang dilabeli.")
        return 0

    new_rows: list[StagingRow] = []
    stats: Counter[str] = Counter()
    style_counts: Counter[str] = Counter()

    for row in rows:
        if row.style.strip():
            stats["untouched_already_labeled"] += 1
            new_rows.append(row)
            continue
        if DROP_TAG in row.notes or PROBABLY_MIE_AYAM_TAG in row.notes:
            stats["untouched_already_tagged"] += 1
            new_rows.append(row)
            continue

        new_style, new_notes = _classify_row(row)
        if new_style:
            stats["labeled"] += 1
            style_counts[new_style] += 1
        elif DROP_TAG in new_notes and DROP_TAG not in row.notes:
            stats["drop"] += 1
        elif PROBABLY_MIE_AYAM_TAG in new_notes:
            stats["probably_mie_ayam"] += 1

        new_rows.append(
            StagingRow(
                filename=row.filename,
                style=new_style,
                source=row.source,
                source_url=row.source_url,
                attribution=row.attribution,
                captured_at=row.captured_at,
                notes=new_notes,
                provider_id=row.provider_id,
            )
        )

    if not args.dry_run:
        write_staging(new_rows, args.staging_csv)

    print(_summarize(stats), file=sys.stderr)
    if style_counts:
        print(file=sys.stderr)
        print("Per-class auto-label:", file=sys.stderr)
        for style in sorted(style_counts):
            print(f"  {style}: {style_counts[style]}", file=sys.stderr)
    print(file=sys.stderr)
    print("Langkah berikut:", file=sys.stderr)
    print(
        f"  - Buka {args.staging_csv}, sortir kolom 'notes':", file=sys.stderr
    )
    print(
        f"      * baris dengan '{DROP_TAG}' -> verifikasi cepat, hapus / tetap kosongkan class",
        file=sys.stderr,
    )
    print(
        f"      * baris dengan '{PROBABLY_MIE_AYAM_TAG}' -> review visual, isi class manual",
        file=sys.stderr,
    )
    print(
        "      * baris yang class-nya sudah terisi -> spot-check sebelum promote",
        file=sys.stderr,
    )
    print(
        "  - Setelah review: uv run python -m scripts.dataset.promote",
        file=sys.stderr,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
