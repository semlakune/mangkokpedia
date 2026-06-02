"""Classifier — wraps the trained PyTorch model and label map into a stable
inference surface for the runtime API.

This module is the single seam between the on-disk model artifact (see the
design's "Model artifact format" section) and the ``POST /classify`` route.
It owns:

* preprocessing (Resize 256 → CenterCrop 224 → ToImage → ToDtype float32 →
  Normalize ImageNet)
* the forward pass (in ``torch.no_grad()``) plus softmax
* per-request latency measurement around forward+softmax only (matches the
  ``inference_ms`` window in ``model.bench``)
* construction of the canonical-order probability tuple and the descending
  top-K with ``CANONICAL_STYLES``-index tie-breaking
* retention of the preprocessed input tensor so downstream
  ``GradCAMGenerator`` does not redo preprocessing

The artifact directory layout consumed here is fixed by the design's
"Model artifact format" section::

    models/<version>/
    ├── weights.pth        # torch.save(state_dict)
    ├── label_map.json     # {"classes": [...8 ids in label-index order...]}
    └── metadata.json      # {"version": "...", "backbone": "...", ...}

``Classifier.load`` validates that ``label_map.classes`` is a permutation of
``CANONICAL_STYLES`` so the ``StyleProbability`` tuple returned by
``predict`` is always in canonical order regardless of how the trainer wrote
the file.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import efficientnet_b0, mobilenet_v3_small, resnet50
from torchvision.transforms import v2 as transforms_v2

from mangkokpedia.data.codec import CANONICAL_STYLES

__all__ = (
    "StyleProbability",
    "ClassifierOutput",
    "Classifier",
    "ClassifierLoadError",
    "NUM_CLASSES",
    "INPUT_SIZE",
    "RESIZE_SIZE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
)


# --- Constants ---------------------------------------------------------------

NUM_CLASSES: int = len(CANONICAL_STYLES)  # 8
"""Number of output classes the classifier head is wired for."""

INPUT_SIZE: tuple[int, int] = (224, 224)
"""Preprocessed tensor spatial size as ``(width, height)``."""

RESIZE_SIZE: int = 256
"""Short-edge resize target before center-cropping to ``INPUT_SIZE``."""

# ImageNet normalization — the backbones in the artifact were trained on
# ImageNet-normalized inputs, so inference must use the same mean/std.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)




# --- Dataclasses -------------------------------------------------------------


@dataclass(frozen=True)
class StyleProbability:
    """A single style's predicted probability.

    ``confidence`` lies in the closed interval ``[0.0, 1.0]`` and
    ``style`` is one of ``CANONICAL_STYLES``.
    """

    style: str
    confidence: float


@dataclass(frozen=True)
class ClassifierOutput:
    """Output of ``Classifier.predict``.

    ``probabilities`` is always in ``CANONICAL_STYLES`` order regardless
    of the label permutation stored in ``label_map.json``; ``top_k`` is
    sorted by descending ``confidence`` with a stable tie-break on the
    style's index in ``CANONICAL_STYLES`` (i.e., alphabetical).
    """

    probabilities: tuple[StyleProbability, ...]  # length == NUM_CLASSES
    top_k: tuple[StyleProbability, ...]  # length == top_k argument
    inference_ms: float  # >= 0.0
    input_tensor: torch.Tensor  # 1x3x224x224, retained for Grad-CAM
    preprocessed_size: tuple[int, int]  # (width, height)


# --- Errors ------------------------------------------------------------------


class ClassifierLoadError(Exception):
    """Raised when ``Classifier.load`` fails to construct a usable
    classifier from the on-disk artifact.

    Carries enough structured context for operators to localize the
    failure: ``artifact_path`` (the directory passed to ``load``) and
    ``reason`` (a short, PII-free description).
    """

    def __init__(self, artifact_path: str, reason: str) -> None:
        self.artifact_path = artifact_path
        self.reason = reason
        super().__init__(f"{artifact_path}: {reason}")


# --- Backbone construction ---------------------------------------------------

_BackboneFactory = Callable[[], nn.Module]


def _build_efficientnet_b0() -> nn.Module:
    """EfficientNet-B0 with an 8-class linear head."""

    model = efficientnet_b0(weights=None)
    # ``classifier`` is a Sequential: [Dropout, Linear(in_features, 1000)].
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    return model


def _build_resnet50() -> nn.Module:
    """ResNet-50 with an 8-class linear head."""

    model = resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)
    return model


def _build_mobilenet_v3_small() -> nn.Module:
    """MobileNetV3-Small with an 8-class linear head."""

    model = mobilenet_v3_small(weights=None)
    # ``classifier`` is a Sequential: [Linear(576, 1024), Hardswish, Dropout,
    # Linear(1024, 1000)].
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    return model


_BACKBONES: Mapping[str, _BackboneFactory] = {
    "efficientnet_b0": _build_efficientnet_b0,
    "resnet50": _build_resnet50,
    "mobilenet_v3_small": _build_mobilenet_v3_small,
}


# --- Preprocessing -----------------------------------------------------------


def _build_inference_transform() -> transforms_v2.Compose:
    """Build the inference preprocessing pipeline.

    Order: Resize short-edge to 256 → CenterCrop 224 → ToImage →
    ToDtype float32 (scales [0,255] → [0,1]) → Normalize with ImageNet
    statistics.

    Returns a ``v2.Compose`` callable that accepts a ``PIL.Image`` and
    returns a 3xHxW float32 tensor.
    """

    return transforms_v2.Compose(
        [
            transforms_v2.Resize(RESIZE_SIZE),
            transforms_v2.CenterCrop(INPUT_SIZE[0]),
            transforms_v2.ToImage(),
            transforms_v2.ToDtype(torch.float32, scale=True),
            transforms_v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


# --- Classifier --------------------------------------------------------------


class Classifier:
    """Inference wrapper around a trained PyTorch backbone.

    Stable surface used by the ``POST /classify`` route. Construction is
    via ``Classifier.load(artifact_path)``; direct instantiation is
    intended for tests.

    Attributes
    ----------
    model_version:
        ``metadata["version"]`` verbatim. Returned to clients in the
        ``model_version`` field of every classification response and the
        ``/health`` body, satisfying Requirement 11.3.
    label_order:
        Canonical (taxonomy) ordering of style ids. Always equal to
        ``CANONICAL_STYLES``; the artifact's ``label_map.classes`` may
        be a permutation of this and is reordered internally.
    """

    model_version: str
    label_order: tuple[str, ...]

    def __init__(
        self,
        *,
        model: nn.Module,
        model_version: str,
        artifact_label_order: tuple[str, ...],
    ) -> None:
        if len(artifact_label_order) != NUM_CLASSES:
            raise ClassifierLoadError(
                "<in-memory>",
                f"label_map.classes must have {NUM_CLASSES} entries, "
                f"got {len(artifact_label_order)}",
            )
        if set(artifact_label_order) != set(CANONICAL_STYLES):
            missing = sorted(set(CANONICAL_STYLES) - set(artifact_label_order))
            unexpected = sorted(set(artifact_label_order) - set(CANONICAL_STYLES))
            raise ClassifierLoadError(
                "<in-memory>",
                f"label_map.classes must be a permutation of CANONICAL_STYLES; "
                f"missing={missing}, unexpected={unexpected}",
            )

        self._model = model.eval()
        self._transform = _build_inference_transform()
        self.model_version = model_version
        self.label_order = CANONICAL_STYLES

        # Permutation that maps an artifact-index logits/probabilities
        # vector into canonical (CANONICAL_STYLES) order. ``probs[i] =
        # raw_probs[self._artifact_to_canonical[i]]`` where ``i`` is the
        # canonical index.
        self._artifact_to_canonical: tuple[int, ...] = tuple(
            artifact_label_order.index(style) for style in CANONICAL_STYLES
        )
        self._artifact_label_order = artifact_label_order

    @property
    def model(self) -> nn.Module:
        """The underlying ``nn.Module``. Exposed for ``GradCAMGenerator``
        to register hooks on a chosen target layer; route handlers
        should not call this directly."""

        return self._model

    # -- Loading --

    @classmethod
    def load(cls, artifact_path: Path | str) -> "Classifier":
        """Load a classifier from the artifact directory.

        Reads ``metadata.json`` (for ``backbone`` and ``version``),
        builds the matching ``nn.Module``, loads ``weights.pth`` into
        it, and validates ``label_map.json`` against
        ``CANONICAL_STYLES``.

        Raises ``ClassifierLoadError`` if any required file is missing,
        if the backbone identifier is unknown, if the weights cannot be
        loaded, or if the label map fails the 8-class invariant.
        """

        path = Path(artifact_path)
        path_str = str(path)
        if not path.is_dir():
            raise ClassifierLoadError(path_str, "artifact path is not a directory")

        metadata = _read_json(path / "metadata.json", path_str)
        label_map = _read_json(path / "label_map.json", path_str)

        backbone = metadata.get("backbone")
        if not isinstance(backbone, str) or backbone == "":
            raise ClassifierLoadError(
                path_str, "metadata.json missing non-empty 'backbone' field"
            )
        if backbone not in _BACKBONES:
            raise ClassifierLoadError(
                path_str,
                f"unknown backbone {backbone!r}; expected one of "
                f"{sorted(_BACKBONES)}",
            )

        version = metadata.get("version")
        if not isinstance(version, str) or version == "":
            raise ClassifierLoadError(
                path_str, "metadata.json missing non-empty 'version' field"
            )

        classes = label_map.get("classes")
        if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
            raise ClassifierLoadError(
                path_str, "label_map.json 'classes' must be a list of strings"
            )
        if len(classes) != NUM_CLASSES:
            raise ClassifierLoadError(
                path_str,
                f"label_map.classes must have {NUM_CLASSES} entries, "
                f"got {len(classes)}",
            )
        if set(classes) != set(CANONICAL_STYLES):
            missing = sorted(set(CANONICAL_STYLES) - set(classes))
            unexpected = sorted(set(classes) - set(CANONICAL_STYLES))
            raise ClassifierLoadError(
                path_str,
                f"label_map.classes must be a permutation of CANONICAL_STYLES; "
                f"missing={missing}, unexpected={unexpected}",
            )

        model = _BACKBONES[backbone]()

        weights_path = path / "weights.pth"
        if not weights_path.is_file():
            raise ClassifierLoadError(path_str, "weights.pth not found")
        try:
            state_dict = torch.load(
                weights_path, map_location="cpu", weights_only=True
            )
        except Exception as exc:  # noqa: BLE001 — surface as ClassifierLoadError
            raise ClassifierLoadError(
                path_str, f"could not load weights.pth: {exc}"
            ) from exc

        try:
            model.load_state_dict(state_dict)
        except Exception as exc:  # noqa: BLE001 — surface as ClassifierLoadError
            raise ClassifierLoadError(
                path_str, f"weights.pth incompatible with backbone {backbone!r}: {exc}"
            ) from exc

        return cls(
            model=model,
            model_version=version,
            artifact_label_order=tuple(classes),
        )

    # -- Inference --

    def predict(
        self, image: Image.Image, *, top_k: int = 3
    ) -> ClassifierOutput:
        """Run inference on a single PIL image.

        Parameters
        ----------
        image:
            ``PIL.Image.Image`` already validated by the
            ``Photo_Validator`` (RGB-converted, ≥ 224×224). The image is
            preprocessed with the inference transform; the resulting
            tensor is returned in ``ClassifierOutput.input_tensor`` so
            ``GradCAMGenerator`` does not redo this work.
        top_k:
            Number of top entries to return. Must be in ``1..NUM_CLASSES``.

        Returns
        -------
        ClassifierOutput
            See dataclass docstring. ``probabilities`` is in canonical
            order; ``top_k`` is sorted by descending confidence with a
            ``CANONICAL_STYLES``-index tie-break.
        """

        if not (1 <= top_k <= NUM_CLASSES):
            raise ValueError(
                f"top_k must be in 1..{NUM_CLASSES}, got {top_k}"
            )

        # Preprocess outside the timed window — ``inference_ms`` measures
        # only forward+softmax to match the bench script's window.
        tensor = self._transform(image)  # 3xHxW float32, CPU
        if tensor.dim() != 3 or tensor.shape[0] != 3:
            raise RuntimeError(
                f"preprocessing produced unexpected shape {tuple(tensor.shape)}"
            )
        input_tensor = tensor.unsqueeze(0)  # 1x3xHxW

        start = time.perf_counter()
        with torch.no_grad():
            logits = self._model(input_tensor)
            raw_probs = torch.softmax(logits, dim=-1).squeeze(0)
        end = time.perf_counter()
        inference_ms = max(0.0, (end - start) * 1000.0)

        if raw_probs.shape != (NUM_CLASSES,):
            raise RuntimeError(
                f"model produced unexpected logits shape "
                f"{tuple(logits.shape)}; expected last dim {NUM_CLASSES}"
            )

        # Reorder artifact-indexed probabilities into canonical order so
        # downstream consumers can rely on the StyleProbability tuple
        # always matching CANONICAL_STYLES.
        probs_canonical: list[float] = [
            float(raw_probs[self._artifact_to_canonical[i]].item())
            for i in range(NUM_CLASSES)
        ]
        probabilities = tuple(
            StyleProbability(style=CANONICAL_STYLES[i], confidence=probs_canonical[i])
            for i in range(NUM_CLASSES)
        )

        # Build descending top-K with a deterministic tie-break on the
        # canonical-styles index. Sorting by ``(-confidence, index)``
        # gives descending confidence and ascending canonical index on
        # ties, matching the design's "taxonomy-index tie-break".
        ordered = sorted(
            range(NUM_CLASSES),
            key=lambda i: (-probs_canonical[i], i),
        )
        top_indices = ordered[:top_k]
        top_k_tuple = tuple(
            StyleProbability(
                style=CANONICAL_STYLES[i],
                confidence=probs_canonical[i],
            )
            for i in top_indices
        )

        # ``preprocessed_size`` is reported as (width, height) per the
        # design's Classifier section.
        height, width = int(input_tensor.shape[-2]), int(input_tensor.shape[-1])
        preprocessed_size = (width, height)

        return ClassifierOutput(
            probabilities=probabilities,
            top_k=top_k_tuple,
            inference_ms=inference_ms,
            input_tensor=input_tensor,
            preprocessed_size=preprocessed_size,
        )


# --- Internal helpers --------------------------------------------------------


def _read_json(path: Path, artifact_path: str) -> dict:
    """Read a JSON object file, raising ``ClassifierLoadError`` on any
    failure. Accepts only top-level objects."""

    if not path.is_file():
        raise ClassifierLoadError(artifact_path, f"{path.name} not found")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ClassifierLoadError(
            artifact_path, f"could not read {path.name}: {exc}"
        ) from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ClassifierLoadError(
            artifact_path, f"{path.name} is not valid JSON: {exc.msg}"
        ) from exc
    if not isinstance(data, dict):
        raise ClassifierLoadError(
            artifact_path, f"{path.name} top-level value must be a JSON object"
        )
    return data
