"""Training orchestration entrypoint for the Mie Ayam classifier.

This module is the **offline** counterpart to
:mod:`mangkokpedia.model.predictor`. It is invoked as
``python -m mangkokpedia.model.trainer ...`` and is never imported by
the runtime API. It runs the design's Stage 1 (frozen-backbone) +
Stage 2 (top-block fine-tune) sequence for a single backbone and
writes the released artifact triple
(``weights.pth`` + ``label_map.json`` + ``metadata.json``) to the
output directory.

Artifact layout (matches design § "Model artifact format")::

    models/<version>/
    ├── weights.pth        # torch.save(state_dict)
    ├── label_map.json     # {"classes": [...8 ids in label-index order...]}
    └── metadata.json      # version, backbone, input_size, preprocessing,
                           # trained_at, git_sha

All three files are written **atomically**: each is first serialized to
a sibling temp path inside the output dir and then promoted via
:func:`os.replace`. This guarantees that a crash mid-write never leaves
a half-formed artifact that ``Classifier.load`` would silently accept.

Stage handoff
-------------
Stage 1 instantiates ``MieAyamLitModule(stage="frozen", pretrained=True)``
and trains for ``--stage1-epochs``. Stage 2 then *re-instantiates* the
module with ``stage="fine_tune"`` and ``pretrained=False`` (we don't
want to re-download ImageNet weights) and copies the Stage 1 weights
into the new module via
``stage2.model.load_state_dict(stage1.model.state_dict())``. The
re-instantiation is required because ``MieAyamLitModule.__init__``
applies the per-stage freeze recipe up-front and ``configure_optimizers``
uses ``self.hparams.stage`` to build the two-group optimizer; mutating
``stage`` on a live module would leave those decisions stale.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch

from mangkokpedia.data.codec import CANONICAL_STYLES
from mangkokpedia.model.datamodule import MieAyamDataModule
from mangkokpedia.model.lightning_module import (
    SUPPORTED_BACKBONES,
    MieAyamLitModule,
)

__all__ = ("main", "build_parser")


# Inference preprocessing block as documented in design § "Model
# artifact format". These values are duplicated in
# ``mangkokpedia.model.predictor`` (which performs the inverse at
# runtime); both must agree because ``Classifier.load`` does not read
# ``metadata.preprocessing`` to drive its transform — it only persists
# what it was trained with for downstream auditing.
_INPUT_SIZE: tuple[int, int] = (224, 224)
_PREPROCESSING: dict[str, Any] = {
    "resize": 256,
    "center_crop": 224,
    "normalize_mean": [0.485, 0.456, 0.406],
    "normalize_std": [0.229, 0.224, 0.225],
}


# --------------------------------------------------------------------------- #
# CLI parsing
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``argparse`` parser for ``python -m ...trainer``.

    Exposed as a public helper so tests can introspect / drive parsing
    without re-running ``main``.
    """

    parser = argparse.ArgumentParser(
        prog="python -m mangkokpedia.model.trainer",
        description=(
            "Train the Mie Ayam classifier (Stage 1 frozen-backbone + "
            "Stage 2 top-block fine-tune) and write the released "
            "artifact triple to the output directory."
        ),
    )
    parser.add_argument(
        "--backbone",
        required=True,
        choices=list(SUPPORTED_BACKBONES),
        help="Which torchvision backbone to train.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help=(
            "Output directory for the artifact triple "
            "(weights.pth, label_map.json, metadata.json). "
            "Created if it does not exist."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/annotations/labels.csv"),
        help="Path to the Labels_Manifest CSV.",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        default=Path("data/raw"),
        help="Root directory under which manifest filenames resolve.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for training and validation.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader worker process count.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for split determinism and the weighted sampler.",
    )
    parser.add_argument(
        "--stage1-epochs",
        type=int,
        default=10,
        help="Number of epochs for Stage 1 (frozen-backbone baseline).",
    )
    parser.add_argument(
        "--stage2-epochs",
        type=int,
        default=20,
        help="Number of epochs for Stage 2 (top-block fine-tune).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help=(
            "Model version identifier written to metadata.json. Defaults "
            "to MANGKOKPEDIA_MODEL_VERSION env var, or a generated "
            "vYYYYMMDD-HHMMSS-<git_sha[:7]> string."
        ),
    )
    return parser


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _capture_git_sha() -> str:
    """Return ``git rev-parse HEAD`` for the current working tree, or
    ``"unknown"`` if the working tree is not a git repo (or git is
    not available). Captured at training time and persisted into
    ``metadata.json`` for traceability.
    """

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except (FileNotFoundError, OSError):
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    sha = result.stdout.strip()
    return sha or "unknown"


def _resolve_version(cli_value: str | None, git_sha: str) -> str:
    """Resolve the artifact version identifier.

    Precedence: ``--version`` CLI flag > ``MANGKOKPEDIA_MODEL_VERSION``
    env var > generated ``vYYYYMMDD-HHMMSS-<git_sha[:7]>``. Generated
    timestamps are UTC for cross-host stability.
    """

    if cli_value:
        return cli_value
    env_value = os.environ.get("MANGKOKPEDIA_MODEL_VERSION")
    if env_value:
        return env_value
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    short_sha = git_sha[:7] if git_sha and git_sha != "unknown" else "unknown"
    return f"v{timestamp}-{short_sha}"


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write ``payload`` to ``path`` atomically.

    Strategy: ``tempfile.NamedTemporaryFile`` in the same directory
    (so the rename stays on the same filesystem and is atomic on
    POSIX), flush + ``os.fsync`` to make the bytes durable before the
    rename, then ``os.replace`` to promote the temp path to the final
    name. ``os.replace`` is atomic and overwrites any pre-existing
    file at ``path``.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    # ``delete=False`` because we need the file to survive the context
    # manager's exit so we can ``os.replace`` it. We clean up via the
    # try/except below if the write fails before the rename.
    fd, tmp_path_str = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        # Best-effort cleanup; swallow errors from the cleanup itself
        # so we re-raise the original exception unchanged.
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, obj: Any) -> None:
    """Serialize ``obj`` to JSON (utf-8, indented, trailing newline)
    and write it atomically via :func:`_atomic_write_bytes`."""

    text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False)
    _atomic_write_bytes(path, (text + "\n").encode("utf-8"))


def _atomic_save_state_dict(path: Path, state_dict: dict[str, torch.Tensor]) -> None:
    """Persist a torch state dict atomically.

    ``torch.save`` writes a binary pickle; we route it through a temp
    file in the destination directory and ``os.replace`` it into place
    so a crashed run never leaves a partially-written ``weights.pth``
    that ``Classifier.load`` would silently accept.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path_str = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_path_str)
    try:
        torch.save(state_dict, str(tmp_path))
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _build_trainer(max_epochs: int) -> pl.Trainer:
    """Construct the per-stage Lightning Trainer.

    The trainer is intentionally minimal: no logger, no checkpoint
    callbacks. The orchestration here is a single fit() call per stage,
    and the artifact is persisted by ``main`` from the final
    ``state_dict``, not from a Lightning checkpoint.
    """

    return pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices="auto",
        logger=False,
        enable_checkpointing=False,
        deterministic=False,
    )


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> int:
    """Run Stage 1 + Stage 2 and write the artifact triple.

    Returns ``0`` on success and a non-zero exit code on failure. The
    exit-code contract is what makes this safe to drive from a shell
    pipeline / Makefile / CI step.
    """

    # Auto-load .env supaya MANGKOKPEDIA_MODEL_VERSION (dan future env
    # vars) ter-resolve tanpa operator manual source-ing.
    from mangkokpedia._dotenv import load_dotenv

    load_dotenv()

    parser = build_parser()
    args = parser.parse_args(argv)

    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    git_sha = _capture_git_sha()
    version = _resolve_version(args.version, git_sha)

    # ------------------------------------------------------------------ #
    # Datamodule (shared between Stage 1 and Stage 2)
    # ------------------------------------------------------------------ #

    dm = MieAyamDataModule(
        manifest_path=args.manifest,
        images_root=args.images_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    dm.setup("fit")

    # ------------------------------------------------------------------ #
    # Stage 1 — frozen-backbone baseline
    # ------------------------------------------------------------------ #

    stage1_module = MieAyamLitModule(
        backbone=args.backbone,
        stage="frozen",
        t_max=args.stage1_epochs,
        pretrained=True,
    )
    stage1_trainer = _build_trainer(args.stage1_epochs)
    stage1_trainer.fit(stage1_module, datamodule=dm)

    # ------------------------------------------------------------------ #
    # Stage 2 — top-block fine-tune
    # ------------------------------------------------------------------ #
    #
    # We rebuild the LightningModule because the per-stage freeze recipe
    # and the two-group optimizer choice are baked into __init__ /
    # configure_optimizers and are keyed off ``hparams.stage``.
    # ``pretrained=False`` avoids a redundant ImageNet weight download —
    # the Stage 1 weights are about to overwrite the backbone anyway.

    stage2_module = MieAyamLitModule(
        backbone=args.backbone,
        stage="fine_tune",
        t_max=args.stage2_epochs,
        pretrained=False,
    )
    stage2_module.model.load_state_dict(stage1_module.model.state_dict())

    stage2_trainer = _build_trainer(args.stage2_epochs)
    stage2_trainer.fit(stage2_module, datamodule=dm)

    # ------------------------------------------------------------------ #
    # Artifact emission (atomic)
    # ------------------------------------------------------------------ #

    weights_path = output_dir / "weights.pth"
    label_map_path = output_dir / "label_map.json"
    metadata_path = output_dir / "metadata.json"

    # Move the final model to CPU before saving so the resulting
    # state_dict is portable across hosts (the runtime predictor loads
    # onto CPU regardless of the training device).
    final_state_dict = {
        key: tensor.detach().cpu()
        for key, tensor in stage2_module.model.state_dict().items()
    }
    _atomic_save_state_dict(weights_path, final_state_dict)

    label_map = {"classes": list(CANONICAL_STYLES)}
    _atomic_write_json(label_map_path, label_map)

    metadata = {
        "version": version,
        "backbone": args.backbone,
        "input_size": list(_INPUT_SIZE),
        "preprocessing": _PREPROCESSING,
        "trained_at": datetime.now(UTC).isoformat(),
        "git_sha": git_sha,
    }
    _atomic_write_json(metadata_path, metadata)

    return 0


if __name__ == "__main__":  # pragma: no cover - thin shell
    sys.exit(main())
