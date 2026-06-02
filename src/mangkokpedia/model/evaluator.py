"""``model.evaluator`` — held-out-split evaluation of a released model
artifact.

Runs the chosen split (``test`` by default) of the Labels_Manifest
through the trained classifier and writes:

* ``metrics.json`` — top-1 accuracy, top-3 accuracy, macro F1, and
  per-class precision / recall / F1 (Requirements 10.1, 10.2, 10.3,
  10.5).
* ``confusion_matrix.json`` — the 8×8 integer confusion matrix with
  canonical (alphabetical) row/column ordering.
* ``confusion_matrix.png`` — the same matrix rendered with matplotlib.
* ``calibration.png`` — a 10-bin reliability diagram of predicted
  top-1 confidence versus observed accuracy.

All four files are written via temp file + ``os.replace`` so a partial
run never leaves a half-written ``metrics.json`` next to a stale
``confusion_matrix.png`` (Requirement 10.7). Each write is wrapped
in its own ``try/except``; on failure the script emits a line to
``stderr`` identifying the file and exits non-zero (Requirement 10.6).

Invocation::

    python -m mangkokpedia.model.evaluator \\
        --model models/<version>/ \\
        --data-split test

Why bypass ``Classifier.predict``?
----------------------------------
The runtime classifier preprocesses with ``torchvision.transforms.v2``
on a ``PIL.Image``. The offline data module already applies its
Albumentations inference transform inside the ``DataLoader`` pipeline,
so during evaluation we feed the transformed tensor batches directly
into ``classifier.model(...)`` and apply softmax — same window as
``inference_ms`` in the runtime, no double preprocessing. The label
permutation between the artifact's ``label_map.json`` and the
canonical (alphabetical) ordering used by the datamodule is handled
explicitly so the metrics are computed against canonical class
indices regardless of how the trainer chose to write the label map.

matplotlib soft dependency
--------------------------
matplotlib is listed under ``[project.optional-dependencies] dev`` in
``pyproject.toml``. The runtime API container does not need it; this
offline tool does. The matplotlib import is performed lazily inside
the PNG-writing helpers so that ``metrics.json`` and
``confusion_matrix.json`` can still be written when matplotlib is not
installed — only the two PNG outputs will fail and report which file
they were attempting to produce.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from mangkokpedia.data.codec import CANONICAL_STYLES
from mangkokpedia.model.datamodule import MieAyamDataModule
from mangkokpedia.model.predictor import Classifier

__all__ = (
    "main",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_IMAGES_ROOT",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_NUM_WORKERS",
    "CALIBRATION_BINS",
    "EXIT_OUTPUT_FAILURE",
)


# --- Constants ---------------------------------------------------------------

NUM_CLASSES: int = len(CANONICAL_STYLES)

DEFAULT_MANIFEST_PATH: Path = Path("data/annotations/labels.csv")
DEFAULT_IMAGES_ROOT: Path = Path("data/raw")
DEFAULT_BATCH_SIZE: int = 32
DEFAULT_NUM_WORKERS: int = 0
DEFAULT_SEED: int = 0

# Number of bins for the reliability diagram. The design's
# "Evaluation pipeline" section calls for "calibration curve (predicted
# confidence vs actual accuracy, 10 bins)".
CALIBRATION_BINS: int = 10

# Process exit code used when one or more output files fail to be
# written. Any non-zero value satisfies Requirement 10.6; 1 is chosen
# as the conventional "generic failure" code so CI scripts that just
# check ``returncode != 0`` continue to work.
EXIT_OUTPUT_FAILURE: int = 1


# --- Inference loop ----------------------------------------------------------


def _load_artifact_label_order(model_dir: Path) -> tuple[str, ...]:
    """Read ``label_map.json`` and return the artifact's class ordering.

    ``Classifier.load`` already validates that this list is a
    permutation of ``CANONICAL_STYLES`` and exposes the canonical
    ordering on ``classifier.label_order``; we re-read the file here
    only to recover the *artifact*-side ordering so we can permute
    model logits into canonical order without touching ``Classifier``
    internals.
    """

    raw = json.loads((model_dir / "label_map.json").read_text(encoding="utf-8"))
    classes = raw["classes"]
    if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
        raise RuntimeError(
            f"{model_dir}/label_map.json: 'classes' must be a list of strings"
        )
    return tuple(classes)


def _select_dataloader(dm: MieAyamDataModule, split: str) -> torch.utils.data.DataLoader:
    if split == "train":
        return dm.train_dataloader()
    if split == "val":
        return dm.val_dataloader()
    if split == "test":
        return dm.test_dataloader()
    raise ValueError(f"unknown data_split {split!r}; expected train|val|test")


def _run_inference(
    classifier: Classifier,
    artifact_classes: tuple[str, ...],
    loader: torch.utils.data.DataLoader,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over ``loader`` and return ``(probs, preds, labels)``.

    ``probs`` is shaped ``(N, NUM_CLASSES)`` and is in canonical
    (``CANONICAL_STYLES``) order: the artifact's label permutation has
    already been applied. ``preds`` is ``argmax(probs, axis=-1)``.
    ``labels`` is shaped ``(N,)`` of canonical indices (the
    ``MieAyamDataModule`` produces labels through ``CLASS_TO_INDEX``,
    which is canonical-ordered by construction).
    """

    perm = torch.tensor(
        [artifact_classes.index(style) for style in CANONICAL_STYLES],
        dtype=torch.long,
    )

    model = classifier.model
    model.eval()

    probs_chunks: list[np.ndarray] = []
    preds_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            x, y = batch
            logits = model(x)
            probs = torch.softmax(logits, dim=-1)
            probs_canonical = probs.index_select(dim=-1, index=perm)
            preds = probs_canonical.argmax(dim=-1)

            probs_chunks.append(probs_canonical.detach().cpu().numpy())
            preds_chunks.append(preds.detach().cpu().numpy())
            label_chunks.append(y.detach().cpu().numpy())

    if not preds_chunks:
        return (
            np.zeros((0, NUM_CLASSES), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )

    probs_arr = np.concatenate(probs_chunks, axis=0).astype(np.float64, copy=False)
    preds_arr = np.concatenate(preds_chunks, axis=0).astype(np.int64, copy=False)
    labels_arr = np.concatenate(label_chunks, axis=0).astype(np.int64, copy=False)
    return probs_arr, preds_arr, labels_arr


# --- Metrics -----------------------------------------------------------------


def _topk_accuracy(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Fraction of rows where ``label`` is among the top-K columns of
    ``probs``. Returns ``0.0`` for an empty input."""

    if probs.shape[0] == 0:
        return 0.0
    # ``argpartition`` is O(N log K) and gives us the indices of the
    # top-K columns in unspecified order, which is sufficient for a
    # "is-the-label-among-them" test.
    top_indices = np.argpartition(probs, kth=-k, axis=-1)[:, -k:]
    return float(np.mean([labels[i] in top_indices[i] for i in range(probs.shape[0])]))


def _compute_metrics(
    probs: np.ndarray, preds: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    """Build the ``metrics.json`` payload."""

    n = int(probs.shape[0])
    if n == 0:
        # Defensive: callers should reject empty splits before reaching
        # here, but we still produce a well-formed payload so the file
        # can serialize.
        per_class = {
            style: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
            for style in CANONICAL_STYLES
        }
        return {
            "n_samples": 0,
            "top1_accuracy": 0.0,
            "top3_accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class": per_class,
            "labels": list(CANONICAL_STYLES),
        }

    top1 = float(np.mean(preds == labels))
    top3 = _topk_accuracy(probs, labels, k=3)
    macro = float(
        f1_score(
            labels,
            preds,
            labels=list(range(NUM_CLASSES)),
            average="macro",
            zero_division=0,
        )
    )

    report = classification_report(
        labels,
        preds,
        labels=list(range(NUM_CLASSES)),
        target_names=list(CANONICAL_STYLES),
        output_dict=True,
        zero_division=0,
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for style in CANONICAL_STYLES:
        entry = report.get(style, {})
        per_class[style] = {
            "precision": float(entry.get("precision", 0.0)),
            "recall": float(entry.get("recall", 0.0)),
            "f1": float(entry.get("f1-score", 0.0)),
            "support": int(entry.get("support", 0)),
        }

    return {
        "n_samples": n,
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "macro_f1": macro,
        "per_class": per_class,
        "labels": list(CANONICAL_STYLES),
    }


def _confusion_matrix_payload(
    cm: np.ndarray,
) -> dict[str, Any]:
    """Build the ``confusion_matrix.json`` payload.

    ``matrix`` is encoded as a list-of-lists of ints. ``labels`` is
    included so consumers don't have to re-derive the row/column
    ordering.
    """

    return {
        "labels": list(CANONICAL_STYLES),
        "matrix": [[int(v) for v in row] for row in cm.tolist()],
    }


def _calibration_bins(
    probs: np.ndarray, preds: np.ndarray, labels: np.ndarray, n_bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(bin_centers, mean_confidence, observed_accuracy)``.

    Bins are uniform on ``[0, 1]``; empty bins are reported with
    ``NaN`` for ``mean_confidence`` and ``observed_accuracy`` so the
    plot can skip them without re-computing the histogram.
    """

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    if probs.shape[0] == 0:
        nan_arr = np.full(n_bins, np.nan, dtype=np.float64)
        return bin_centers, nan_arr, nan_arr.copy()

    confidences = probs.max(axis=-1)
    correct = (preds == labels).astype(np.float64)

    # ``digitize`` with ``right=True`` puts probability 1.0 into the
    # last bin; with ``right=False`` it would land in an out-of-range
    # bin index. Indices returned are 1-based, so we shift to 0-based.
    bin_idx = np.digitize(confidences, bin_edges[1:-1], right=False)

    mean_conf = np.full(n_bins, np.nan, dtype=np.float64)
    observed_acc = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.any():
            mean_conf[b] = float(confidences[mask].mean())
            observed_acc[b] = float(correct[mask].mean())

    return bin_centers, mean_conf, observed_acc


# --- Atomic writers ----------------------------------------------------------


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically.

    Writes to a sibling temp file then ``os.replace``-s into place so a
    crash mid-write never leaves a partial file alongside the artifact.
    Cleans up the temp file on any error path.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path_str = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_bytes(path, text.encode("utf-8"))


def _render_confusion_matrix_png(cm: np.ndarray) -> bytes:
    """Render the 8×8 confusion matrix as a PNG byte string.

    Uses the matplotlib ``Agg`` backend so this function works in
    headless environments (CI, training boxes without an X server).
    Raises whatever matplotlib raises if it isn't installed; the
    caller wraps this in a ``try/except`` and surfaces a structured
    error.
    """

    import matplotlib

    matplotlib.use("Agg", force=True)
    import io

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 7.0), dpi=120)
    im = ax.imshow(cm, cmap="Blues", aspect="equal")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CANONICAL_STYLES, rotation=45, ha="right")
    ax.set_yticklabels(CANONICAL_STYLES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")

    # Annotate cells with their integer count for readability.
    max_value = cm.max() if cm.size else 0
    threshold = max_value / 2.0 if max_value > 0 else 0.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            value = int(cm[i, j])
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=8,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format="png")
    finally:
        plt.close(fig)
    return buffer.getvalue()


def _render_calibration_png(
    probs: np.ndarray, preds: np.ndarray, labels: np.ndarray
) -> bytes:
    """Render the 10-bin reliability diagram as a PNG byte string."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import io

    import matplotlib.pyplot as plt

    bin_centers, mean_conf, observed_acc = _calibration_bins(
        probs, preds, labels, CALIBRATION_BINS
    )

    fig, ax = plt.subplots(figsize=(6.5, 6.5), dpi=120)
    # Diagonal reference: a perfectly calibrated classifier sits on
    # ``observed = predicted``.
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", label="ideal")

    valid = ~np.isnan(observed_acc)
    if valid.any():
        ax.plot(
            mean_conf[valid],
            observed_acc[valid],
            marker="o",
            color="tab:blue",
            label="observed",
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted top-1 confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"Reliability diagram ({CALIBRATION_BINS} bins)")
    ax.set_xticks(np.linspace(0.0, 1.0, CALIBRATION_BINS + 1))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left")
    fig.tight_layout()

    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format="png")
    finally:
        plt.close(fig)
    return buffer.getvalue()


# --- Output orchestration ----------------------------------------------------


def _write_outputs(
    output_dir: Path,
    metrics: dict[str, Any],
    cm: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    labels: np.ndarray,
) -> list[str]:
    """Attempt to write all four output files. Returns the list of
    filenames whose write failed; emits a structured error to
    ``stderr`` for each failure (Requirement 10.6).

    Each file is wrapped in its own ``try/except`` so a failure to
    write one file does not skip the others, which makes
    troubleshooting easier (e.g., matplotlib missing → both PNGs fail
    but both JSONs still land).
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    cm_payload = _confusion_matrix_payload(cm)

    # Order matters for failure reporting; structured-data outputs
    # come first so the stderr ordering matches a human's reading
    # priority.
    plan: list[tuple[str, Callable[[Path], None]]] = [
        ("metrics.json", lambda p: _atomic_write_json(p, metrics)),
        (
            "confusion_matrix.json",
            lambda p: _atomic_write_json(p, cm_payload),
        ),
        (
            "confusion_matrix.png",
            lambda p: _atomic_write_bytes(p, _render_confusion_matrix_png(cm)),
        ),
        (
            "calibration.png",
            lambda p: _atomic_write_bytes(
                p, _render_calibration_png(probs, preds, labels)
            ),
        ),
    ]

    failed: list[str] = []
    for filename, writer in plan:
        target = output_dir / filename
        try:
            writer(target)
        except Exception as exc:  # noqa: BLE001 — surface every failure
            print(f"failed to write {filename}: {exc}", file=sys.stderr)
            failed.append(filename)

    return failed


# --- CLI ---------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mangkokpedia.model.evaluator",
        description=(
            "Evaluate a released model artifact on a held-out split and "
            "write metrics.json, confusion_matrix.json, "
            "confusion_matrix.png, and calibration.png."
        ),
    )
    parser.add_argument(
        "--model",
        dest="model_dir",
        type=Path,
        required=True,
        help="Path to the model artifact directory (e.g. models/v1.2.3/).",
    )
    parser.add_argument(
        "--data-split",
        dest="data_split",
        type=str,
        default="test",
        choices=("train", "val", "test"),
        help="Which split of the manifest to evaluate (default: test).",
    )
    parser.add_argument(
        "--manifest",
        dest="manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Labels_Manifest CSV path (default: {DEFAULT_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--images-root",
        dest="images_root",
        type=Path,
        default=DEFAULT_IMAGES_ROOT,
        help=f"Image root directory (default: {DEFAULT_IMAGES_ROOT}).",
    )
    parser.add_argument(
        "--output",
        dest="output",
        type=Path,
        default=None,
        help=(
            "Directory to write metrics/confusion_matrix/calibration "
            "outputs into. Defaults to the model artifact directory."
        ),
    )
    parser.add_argument(
        "--batch-size",
        dest="batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"DataLoader batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--num-workers",
        dest="num_workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help=f"DataLoader worker count (default: {DEFAULT_NUM_WORKERS}).",
    )
    parser.add_argument(
        "--seed",
        dest="seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Datamodule seed for split determinism (default: {DEFAULT_SEED}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns the process exit code."""

    args = _build_parser().parse_args(argv)

    # Inference-only: no need for autograd anywhere on this path.
    torch.set_grad_enabled(False)

    classifier = Classifier.load(args.model_dir)
    artifact_classes = _load_artifact_label_order(args.model_dir)

    dm = MieAyamDataModule(
        manifest_path=args.manifest,
        images_root=args.images_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    # ``setup`` builds train/val/test datasets together (the cost is
    # dominated by the manifest parse). The ``stage`` argument is
    # accepted for Lightning compatibility but ignored by the
    # datamodule.
    dm.setup("test")

    loader = _select_dataloader(dm, args.data_split)

    probs, preds, labels = _run_inference(classifier, artifact_classes, loader)

    if probs.shape[0] == 0:
        print(
            f"error: '{args.data_split}' split produced zero rows from manifest "
            f"{args.manifest}",
            file=sys.stderr,
        )
        return EXIT_OUTPUT_FAILURE

    metrics = _compute_metrics(probs, preds, labels)
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))

    output_dir: Path = args.output if args.output is not None else args.model_dir

    failed = _write_outputs(output_dir, metrics, cm, probs, preds, labels)

    if failed:
        print(
            f"error: {len(failed)} output file(s) failed to write: "
            f"{', '.join(failed)}",
            file=sys.stderr,
        )
        return EXIT_OUTPUT_FAILURE

    print(
        f"evaluator: model_version={classifier.model_version} "
        f"split={args.data_split} "
        f"n={metrics['n_samples']} "
        f"top1={metrics['top1_accuracy']:.4f} "
        f"top3={metrics['top3_accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} "
        f"-> {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
