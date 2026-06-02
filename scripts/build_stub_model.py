"""Build a stub model artifact with random weights for end-to-end testing.

This produces a `models/<version>/` directory layout that
`Classifier.load(...)` accepts:

    models/<version>/
    ├── weights.pth        # random-init mobilenet_v3_small state_dict
    ├── label_map.json     # canonical 8-class list
    └── metadata.json      # version, backbone, preprocessing, ...

Predictions will be useless (random), but the API surface (`/health`,
`/classify`, Grad-CAM) becomes exercisable without a real dataset.

Usage:
    uv run python scripts/build_stub_model.py --output models/v0.1.0-stub

Then start the API with:
    export MANGKOKPEDIA_MODEL_DIR=models/v0.1.0-stub
    uv run uvicorn mangkokpedia.api.app:create_app --factory --reload --port 8000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

# Make the local `src/` importable when running as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mangkokpedia.data.codec import CANONICAL_STYLES  # noqa: E402

NUM_CLASSES = len(CANONICAL_STYLES)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, obj: object) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_save_state_dict(path: Path, state_dict: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_str)
    try:
        torch.save(state_dict, str(tmp))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/v0.1.0-stub"),
        help="Output directory for the stub artifact.",
    )
    parser.add_argument(
        "--backbone",
        choices=("mobilenet_v3_small",),
        default="mobilenet_v3_small",
        help="Backbone to instantiate (only mobilenet supported here for speed).",
    )
    parser.add_argument(
        "--version",
        default="v0.1.0-stub",
        help="Version string written to metadata.json.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    out: Path = args.output
    out.mkdir(parents=True, exist_ok=True)

    # Build the backbone with a fresh 8-class head, random weights only.
    model = mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    model.eval()

    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    _atomic_save_state_dict(out / "weights.pth", state_dict)

    _atomic_write_json(out / "label_map.json", {"classes": list(CANONICAL_STYLES)})

    metadata = {
        "version": args.version,
        "backbone": args.backbone,
        "input_size": [224, 224],
        "preprocessing": {
            "resize": 256,
            "center_crop": 224,
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
        },
        "trained_at": datetime.now(UTC).isoformat(),
        "git_sha": "stub",
        "note": "Random weights — predictions are not meaningful. For dev only.",
    }
    _atomic_write_json(out / "metadata.json", metadata)

    print(f"Stub artifact written to: {out}")
    print(f"  - weights.pth ({(out / 'weights.pth').stat().st_size:,} bytes)")
    print(f"  - label_map.json")
    print(f"  - metadata.json (version={args.version})")
    print()
    print("To use it:")
    print(f"  export MANGKOKPEDIA_MODEL_DIR={out}")
    print("  uv run uvicorn mangkokpedia.api.app:create_app --factory --reload --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
