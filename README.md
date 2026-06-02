# Mangkokpedia

> Setiap mangkok punya cerita.

ML-powered web app yang mengklasifikasi gaya / aliran mie ayam dari foto,
menjelaskan elemen visual yang membuatnya khas (Grad-CAM), dan menyajikan
narasi edukasi food heritage dalam Bahasa Indonesia.

8 kelas: `bakso`, `bangka`, `ceker`, `jakarta_gerobak`, `pangsit`, `solo`,
`wonogiri`, `yamin`.

## Stack

- **Backend** — Python 3.12, FastAPI, PyTorch + torchvision, PyTorch Lightning,
  Albumentations, pytorch-grad-cam, Pydantic v2
- **Frontend** — Bun, React 19, Vite, TypeScript, TailwindCSS v4, shadcn/ui,
  recharts, react-dropzone, sonner, react-router
- **Tooling** — `uv` untuk Python deps, `bun` untuk JS deps

## Struktur singkat

```
src/mangkokpedia/
├── api/                # FastAPI app, routes, schemas, photo validator,
│                       # response builder, structured logging
├── data/               # codec (taxonomy + descriptions), Labels_Manifest
│                       # validator/exporter, Dataset_Curator (collector,
│                       # annotator CLI, augmenter, splitter)
└── model/              # Classifier, GradCAMGenerator, LightningModule +
                        # DataModule, trainer, evaluator, p95 bench

frontend/src/           # React app: routes/, components/, hooks/, lib/
scripts/                # build_stub_model.py, dataset/ builder
data/                   # annotations/ (taxonomy, labels.csv), external/
                        # (descriptions), raw/, staging/
models/<version>/       # weights.pth, label_map.json, metadata.json
```

## Setup

### 1. Python deps

```bash
uv sync --extra dev
```

### 2. Frontend deps

```bash
cd frontend
bun install
```

### 3. Environment

```bash
cp .env.example .env
cp frontend/.env.example frontend/.env.local
```

Edit kedua file sesuai kebutuhan. Lihat `.env.example` untuk dokumentasi
per-variable. Semua API key dataset builder optional.

## Cara jalanin

Sebelum ada model yang dilatih, bikin stub artifact dulu supaya backend
bisa load classifier dan jawab 200 di `/health` + `/classify`:

```bash
uv run python scripts/build_stub_model.py --output models/v0.1.0-stub
```

Stub menggunakan random weights — prediksi tidak bermakna, tapi cukup untuk
mengetes wiring end-to-end (Grad-CAM beneran jalan, response shape valid).

### Backend

```bash
uv run uvicorn mangkokpedia.api.app:create_app --factory --reload --port 8000
```

`.env` di root repo akan auto-loaded oleh `create_app()`. Variable yang
sudah di-set di shell tetap menang. Kalau prefer manual:
`set -a; source .env; set +a` lalu jalankan uvicorn.

API: http://localhost:8000 · OpenAPI: http://localhost:8000/docs

Endpoint: `GET /health`, `GET /styles`, `GET /styles/{style}`, `POST /classify`

### Frontend

```bash
cd frontend
bun run dev
```

UI: http://localhost:5173

## Dataset builder

Auto-download foto dari sumber CC / free-license, simpan ke staging dengan
label tentatif, review manual, lalu promote ke `data/annotations/labels.csv`.

```bash
# 1. Download (default: wikimedia + openverse, no API key needed)
uv run python -m scripts.dataset.build \
  --query "mie ayam" \
  --query "chicken noodle indonesia" \
  --limit-per-provider 30

# 2. Buka data/annotations/staging.csv di editor / spreadsheet,
#    isi kolom `class` per baris (style id atau kosongkan untuk skip)

# 3. Promote
uv run python -m scripts.dataset.promote --dry-run    # preview
uv run python -m scripts.dataset.promote              # eksekusi
```

Provider yang didukung: `wikimedia`, `openverse` (no key), `unsplash`, `pexels`,
`pixabay` (need API key, semua daftar gratis). Detail di
[`scripts/dataset/README.md`](scripts/dataset/README.md).

## Training

Setelah dataset siap (`data/annotations/labels.csv` + foto di `data/raw/`):

```bash
uv run python -m mangkokpedia.model.trainer \
  --backbone mobilenet_v3_small \
  --output models/v0.1.0
```

Lalu point backend ke artifact baru:

```bash
export MANGKOKPEDIA_MODEL_DIR=models/v0.1.0
# restart uvicorn
```

Backbone alternatif: `efficientnet_b0`, `resnet50`. Comparison ada di
`design.md` ("ML pipeline").

## Evaluasi & benchmark

```bash
# Metrics + confusion matrix + calibration plot
uv run python -m mangkokpedia.model.evaluator \
  --model models/v0.1.0 \
  --data-split test

# p95 latency bench (CPU, single-thread)
uv run python -m mangkokpedia.model.bench --model models/v0.1.0
```

## Tests

```bash
# Backend
uv run pytest tests/ -q

# Frontend (typecheck + unit test setup)
cd frontend
bun run typecheck
bun run test
```

## Spec

Spec lengkap (requirements + design + tasks) ada di
[`.kiro/specs/mangkokpedia/`](.kiro/specs/mangkokpedia/). Property-based test
yang masih optional (`[ ]*` di tasks.md) belum semua dieksekusi.

## Privacy

Foto upload **tidak pernah** disimpan di server. Bytes upload, decoded
`PIL.Image`, dan tensor preprocessed dilepas via `try/finally` + `gc.collect()`
sebelum response dikirim. Log structured pakai allow-list filter yang
men-drop `bytes`/`PIL.Image`/`torch.Tensor` extras secara default.

Lihat Requirement 8 di `requirements.md`.

## Etika dataset

Setiap foto di `labels.csv` wajib punya `source`, `source_url`, dan
`attribution`. Foto non-personal **tidak pernah** dipublikasikan ulang ke
artifact dataset; `export_published_manifest` hanya menulis CSV (Requirement
9.5). Halaman About frontend menampilkan daftar atribusi sumber.
