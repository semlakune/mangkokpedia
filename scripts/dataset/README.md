# Dataset builder

Auto-download foto mie ayam dari sumber CC / free-license, simpan ke
staging dengan label tentatif (kosong = perlu review). Setelah operator
mengisi label di staging CSV, jalankan `promote` untuk memindahkan
baris valid ke `data/annotations/labels.csv`.

## Flow

```
search per query → download bytes → data/staging/<provider>/<file>
                                  → append baris ke data/annotations/staging.csv
                                    (class kosong)

review manual: isi kolom `class` di staging.csv

promote → file dipindah ke data/raw/<class>/<file>
        → baris di-append ke data/annotations/labels.csv
        → baris dihapus dari staging
```

## Sumber yang didukung

| Source | API key | Lisensi |
|---|---|---|
| `wikimedia` | tidak | CC-BY / CC-BY-SA / Public Domain |
| `openverse` | tidak | aggregator CC |
| `unsplash` | `UNSPLASH_ACCESS_KEY` | Unsplash License |
| `pexels` | `PEXELS_API_KEY` | Pexels License |
| `pixabay` | `PIXABAY_API_KEY` | Pixabay Content License |

Provider tanpa API key di environment akan dilewati otomatis dengan
log warning.

## Setup API key (opsional)

```bash
# Daftar gratis di:
#   https://unsplash.com/developers
#   https://www.pexels.com/api/
#   https://pixabay.com/api/docs/

export UNSPLASH_ACCESS_KEY="..."
export PEXELS_API_KEY="..."
export PIXABAY_API_KEY="..."
```

## Cara pakai

### 1. Build (download)

```bash
# Default: wikimedia + openverse, 30 item per query per provider.
uv run python -m scripts.dataset.build \
  --query "mie ayam" \
  --query "chicken noodle indonesia" \
  --query "yamin noodle"

# Pilih provider dan limit eksplisit.
uv run python -m scripts.dataset.build \
  --query "mie ayam wonogiri" \
  --provider wikimedia \
  --provider unsplash \
  --provider pexels \
  --limit-per-provider 50

### 2. Review manual

Buka `data/annotations/staging.csv` di editor atau spreadsheet. Untuk
setiap baris:

- **Foto valid mie ayam** → isi kolom `class` dengan salah satu:
  `bakso`, `bangka`, `ceker`, `jakarta_gerobak`, `pangsit`, `solo`,
  `wonogiri`, `yamin`.
- **Foto bukan mie ayam** atau **kualitas jelek** → kosongkan `class`
  atau hapus barisnya. Promote akan abaikan baris dengan `class` kosong.
- **Atribusi sudah ter-isi otomatis** dari API; tidak perlu disentuh.
- **`captured_at`** boleh diisi kalau Anda tahu tanggalnya (ISO 8601:
  `YYYY-MM-DD`). Boleh dikosongkan.

Tip: import staging.csv ke Google Sheets atau LibreOffice Calc supaya
bisa lihat preview foto via formula `=IMAGE("data/staging/<provider>/<filename>")`
(perlu adjustment path untuk URL).

### 3. Promote

```bash
# Dry run dulu untuk lihat apa yang akan dipindahkan.
uv run python -m scripts.dataset.promote --dry-run

# Eksekusi.
uv run python -m scripts.dataset.promote
```

Setelah promote:
- File yang dipromote ada di `data/raw/<class>/<filename>`.
- Baris di `labels.csv` ter-append, sudah lewat `validate_row`
  (Requirement 9: source vocabulary, attribution non-personal, ISO
  8601 captured_at, dll).
- Baris staging-nya dihapus. Pakai `--keep-staging` kalau mau debug.

## Tips query

Mie ayam regional sulit di-tag dari hasil search (mayoritas hasil akan
generic "chicken noodle"). Strategi:

1. Mulai dari query luas: `"mie ayam"`, `"chicken noodle indonesia"`,
   `"indonesian noodle bowl"`.
2. Untuk styles yang langka (`wonogiri`, `solo`, `bangka`, `ceker`,
   `jakarta_gerobak`, `yamin`), sumber yang paling produktif adalah
   foto pribadi survey lapangan, bukan stock photo.
3. `pangsit` dan `bakso` lebih banyak di stock photo karena umum.

## Lisensi & atribusi

Semua provider menyimpan `attribution` lengkap di setiap baris staging.
Saat foto dipromote ke `labels.csv`, atribusi tetap terbawa. Halaman
About frontend membaca atribusi ini.

**Jangan publikasikan ulang dataset image bytes untuk source non-`personal`.**
`export_published_manifest` di `mangkokpedia.data.manifest` hanya
menulis CSV (Requirement 9.5), tidak pernah meng-copy bytes ke artifact
publik. Kalau Anda mau publish dataset, hanya rilis CSV-nya saja.
