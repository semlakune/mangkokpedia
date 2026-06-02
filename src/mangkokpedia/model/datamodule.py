"""LightningDataModule for the Mie Ayam classifier — wires the
Labels_Manifest, the splitter, and the Albumentations transforms into
the PyTorch Lightning training loop.

This module is part of the **offline** ML pipeline. The runtime API
never imports it; preprocessing for ``POST /classify`` is handled
inside :mod:`mangkokpedia.model.predictor` with torchvision's v2
transforms instead. Keeping Albumentations and Lightning out of the
request hot path is intentional and matches the design's
"Offline pipeline isolated from runtime" principle.

Behavior summary
----------------
:class:`MieAyamDataset` is a thin map-style ``torch.utils.data.Dataset``
that loads an image from ``images_root / row.filename``, passes it
through an Albumentations ``Compose`` (``transform(image=arr)["image"]``)
and returns ``(tensor, class_index)``. ``class_index`` is the integer
position of ``row.style`` in :data:`mangkokpedia.data.codec.CANONICAL_STYLES`,
i.e. alphabetical order, so the labelling lines up with the
``label_map.json`` convention used by the trained artifact.

:class:`MieAyamDataModule` parses the manifest with
:func:`mangkokpedia.data.manifest.parse_manifest`, partitions rows
with :func:`mangkokpedia.data.splitter.split_indices` (so no
``source_url`` group straddles two splits and every canonical class
has at least one test row), builds three datasets (train uses
``build_train_transform``; val/test use ``build_inference_transform``),
and during ``setup`` decides whether the train DataLoader needs a
``WeightedRandomSampler``. The decision rule, per the design's
"Class-imbalance handling" section, is: count rows per canonical
class on the *train* split; if any class with count > 0 falls strictly
below ``0.75 × median_count``, enable the sampler with per-row
weights ``1 / sqrt(class_count_for_that_row)``. Otherwise rely on
``shuffle=True``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from mangkokpedia.data.augmenter import (
    build_inference_transform,
    build_train_transform,
)
from mangkokpedia.data.codec import CANONICAL_STYLES
from mangkokpedia.data.manifest import LabelsManifestRow, parse_manifest
from mangkokpedia.data.splitter import split_indices

__all__ = (
    "MieAyamDataset",
    "MieAyamDataModule",
    "CLASS_TO_INDEX",
    "IMBALANCE_RATIO_THRESHOLD",
)


# ``CLASS_TO_INDEX`` maps a canonical style id to its integer label.
# The position of each style in ``CANONICAL_STYLES`` (alphabetical) is
# its label index by construction, so building the mapping once at
# module import keeps ``__getitem__`` cheap on the data-loader hot path.
CLASS_TO_INDEX: dict[str, int] = {
    style: idx for idx, style in enumerate(CANONICAL_STYLES)
}

# A class counts as "underrepresented" — and triggers the
# WeightedRandomSampler — when its train-split count is strictly below
# ``IMBALANCE_RATIO_THRESHOLD × median(class_counts)``. The 0.75 value
# is taken verbatim from the design's "Class-imbalance handling" section.
IMBALANCE_RATIO_THRESHOLD: float = 0.75


def _load_image_rgb(path: Path) -> np.ndarray:
    """Load ``path`` as a contiguous H×W×3 RGB ``uint8`` array suitable
    for Albumentations. Pillow handles JPEG, PNG, and (with
    ``pillow_heif``) HEIC; the conversion to RGB normalizes grayscale
    or palette-mode inputs to three channels."""

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return np.array(rgb, dtype=np.uint8, copy=True)


class MieAyamDataset(Dataset[tuple[torch.Tensor, int]]):
    """Map-style dataset over a slice of a parsed Labels_Manifest.

    Parameters
    ----------
    rows:
        Rows from a Labels_Manifest tuple (see
        :func:`mangkokpedia.data.manifest.parse_manifest`). The
        dataset takes a defensive copy so mutating the source iterable
        does not change the dataset.
    images_root:
        Root directory under which ``row.filename`` resolves to the
        actual image file (typically ``data/raw/``).
    transform:
        An Albumentations ``Compose`` whose final stage is
        ``ToTensorV2``. Called as ``transform(image=ndarray)`` and
        expected to return a ``dict`` with key ``"image"`` carrying a
        ``torch.Tensor``.

    ``__getitem__`` returns ``(tensor, class_index_int)`` where
    ``class_index_int`` is the canonical-styles position of ``row.style``.
    """

    def __init__(
        self,
        rows: Sequence[LabelsManifestRow],
        images_root: Path,
        transform: Any,
    ) -> None:
        self._rows: tuple[LabelsManifestRow, ...] = tuple(rows)
        self._images_root: Path = Path(images_root)
        self._transform = transform

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self._rows[index]
        image_path = self._images_root / row.filename
        image = _load_image_rgb(image_path)
        # Albumentations Compose returns a dict keyed by "image".
        out = self._transform(image=image)
        tensor: torch.Tensor = out["image"]
        label_idx = CLASS_TO_INDEX[row.style]
        return tensor, label_idx


class MieAyamDataModule(pl.LightningDataModule):
    """LightningDataModule for the Mie Ayam classifier.

    Parameters
    ----------
    manifest_path:
        Path to ``data/annotations/labels.csv``. Parsed via
        :func:`mangkokpedia.data.manifest.parse_manifest`, which is
        fail-fast on any invalid row.
    images_root:
        Root directory under which manifest filenames resolve. Passed
        to :class:`MieAyamDataset` for every split.
    batch_size:
        Mini-batch size shared across train / val / test loaders.
    num_workers:
        DataLoader worker process count. ``0`` means single-process
        loading (useful in tests).
    seed:
        Forwarded to :func:`split_indices` for fold determinism and
        used to seed a ``torch.Generator`` for the
        ``WeightedRandomSampler`` so re-runs with identical inputs
        produce identical batches.
    val_ratio / test_ratio / n_splits:
        Forwarded to :func:`split_indices` (defaults match the
        splitter's defaults).
    pin_memory / persistent_workers:
        Forwarded to ``DataLoader``. Defaults are conservative:
        ``pin_memory=False`` (training targets CPU/MPS first) and
        ``persistent_workers=False``.

    Attributes set during ``setup``:

    ``class_to_index``
        Alphabetical mapping from style id to label index. Stable
        across runs.
    ``class_counts``
        Tuple of per-class counts on the *train* split (length 8,
        canonical order).
    ``enable_weighted_sampling``
        ``True`` when at least one class with count > 0 is below the
        ``0.75 × median`` threshold. ``train_dataloader`` reads this
        to decide between ``WeightedRandomSampler`` and ``shuffle=True``.
    """

    # Exposed as a class attribute so callers can read the canonical
    # mapping without first calling ``setup``.
    class_to_index: dict[str, int] = CLASS_TO_INDEX

    def __init__(
        self,
        manifest_path: Path,
        images_root: Path,
        batch_size: int = 32,
        num_workers: int = 4,
        seed: int = 0,
        *,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        n_splits: int = 5,
        pin_memory: bool = False,
        persistent_workers: bool = False,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.images_root = Path(images_root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.n_splits = n_splits
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers

        # Populated in ``setup``.
        self._rows: tuple[LabelsManifestRow, ...] | None = None
        self.train_dataset: MieAyamDataset | None = None
        self.val_dataset: MieAyamDataset | None = None
        self.test_dataset: MieAyamDataset | None = None
        self._train_sampler: WeightedRandomSampler | None = None
        self.enable_weighted_sampling: bool = False
        self.class_counts: tuple[int, ...] | None = None

    # ------------------------------------------------------------------ #
    # Lightning hooks
    # ------------------------------------------------------------------ #

    def prepare_data(self) -> None:  # pragma: no cover - file-system check only
        """Sanity-check that the manifest and images_root exist. No
        downloads or other side-effects are performed."""

        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"manifest_path does not exist: {self.manifest_path}"
            )
        if not self.images_root.is_dir():
            raise FileNotFoundError(
                f"images_root does not exist: {self.images_root}"
            )

    def setup(self, stage: str | None = None) -> None:
        """Parse the manifest, split indices, and build the three
        datasets plus the optional ``WeightedRandomSampler``.

        ``stage`` is accepted for Lightning compatibility but ignored —
        all three datasets are built together because the cost is
        dominated by the manifest parse, which is cheap. ``setup`` is
        idempotent: re-invocations after the first are no-ops.
        """

        if self._rows is not None:
            return

        rows = parse_manifest(self.manifest_path)
        if not rows:
            raise ValueError(
                f"manifest at {self.manifest_path} contains no rows"
            )

        train_idx, val_idx, test_idx = split_indices(
            rows,
            n_splits=self.n_splits,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            seed=self.seed,
        )

        train_rows = tuple(rows[i] for i in train_idx)
        val_rows = tuple(rows[i] for i in val_idx)
        test_rows = tuple(rows[i] for i in test_idx)

        self._rows = rows

        self.train_dataset = MieAyamDataset(
            train_rows,
            self.images_root,
            build_train_transform(),
        )
        self.val_dataset = MieAyamDataset(
            val_rows,
            self.images_root,
            build_inference_transform(),
        )
        self.test_dataset = MieAyamDataset(
            test_rows,
            self.images_root,
            build_inference_transform(),
        )

        # --- Class imbalance handling on the train split -------------- #
        class_counts = [0] * len(CANONICAL_STYLES)
        for row in train_rows:
            class_counts[CLASS_TO_INDEX[row.style]] += 1
        self.class_counts = tuple(class_counts)

        # Compute the median over present classes only. A zero count
        # means the splitter happened to leave a class out of train and
        # contributes no rows whose weight could be looked up; including
        # zeros in the median would understate it.
        nonzero_counts = [c for c in class_counts if c > 0]
        if nonzero_counts:
            median_count = float(np.median(nonzero_counts))
            threshold = IMBALANCE_RATIO_THRESHOLD * median_count
            imbalanced = any(0 < c < threshold for c in class_counts)
        else:
            imbalanced = False

        if imbalanced:
            # Per-row weight = 1 / sqrt(count_of_that_row's_class). The
            # sampler is seeded so re-runs are reproducible given the
            # same seed.
            per_class_weight = [
                0.0 if c == 0 else 1.0 / math.sqrt(c) for c in class_counts
            ]
            sample_weights = [
                per_class_weight[CLASS_TO_INDEX[row.style]]
                for row in train_rows
            ]
            generator = torch.Generator()
            generator.manual_seed(self.seed)
            self._train_sampler = WeightedRandomSampler(
                weights=torch.tensor(sample_weights, dtype=torch.double),
                num_samples=len(train_rows),
                replacement=True,
                generator=generator,
            )
            self.enable_weighted_sampling = True
        else:
            self._train_sampler = None
            self.enable_weighted_sampling = False

    # ------------------------------------------------------------------ #
    # DataLoader factories
    # ------------------------------------------------------------------ #

    def _common_loader_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
        }
        if self.num_workers > 0:
            kwargs["persistent_workers"] = self.persistent_workers
        return kwargs

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError(
                "MieAyamDataModule.setup() must be called before "
                "train_dataloader()"
            )
        kwargs = self._common_loader_kwargs()
        if self._train_sampler is not None:
            return DataLoader(
                self.train_dataset,
                sampler=self._train_sampler,
                shuffle=False,
                drop_last=False,
                **kwargs,
            )
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            drop_last=False,
            **kwargs,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError(
                "MieAyamDataModule.setup() must be called before "
                "val_dataloader()"
            )
        return DataLoader(
            self.val_dataset,
            shuffle=False,
            drop_last=False,
            **self._common_loader_kwargs(),
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError(
                "MieAyamDataModule.setup() must be called before "
                "test_dataloader()"
            )
        return DataLoader(
            self.test_dataset,
            shuffle=False,
            drop_last=False,
            **self._common_loader_kwargs(),
        )
