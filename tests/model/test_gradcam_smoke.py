"""Smoke test for ``GradCAMGenerator.explain``.

Builds a tiny on-disk model artifact backed by ``efficientnet_b0`` (random
weights), loads it through :class:`Classifier`, and runs ``explain`` end to
end. Asserts the returned PNG decodes correctly and matches
``preprocessed_size``. This exercises the same artifact-loading path the
runtime API uses without depending on a trained checkpoint.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mangkokpedia.data.codec import CANONICAL_STYLES
from mangkokpedia.model.gradcam import (
    GradCAMGenerator,
    HeatmapResult,
    target_layer_for_efficientnet,
)
from mangkokpedia.model.predictor import (
    INPUT_SIZE,
    Classifier,
)


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _write_artifact(tmp_path: Path) -> Path:
    """Write a minimal ``efficientnet_b0`` artifact with random weights."""

    from torchvision.models import efficientnet_b0

    artifact_dir = tmp_path / "v0"
    artifact_dir.mkdir()

    model = efficientnet_b0(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, len(CANONICAL_STYLES))
    torch.save(model.state_dict(), artifact_dir / "weights.pth")

    (artifact_dir / "label_map.json").write_text(
        json.dumps({"classes": list(CANONICAL_STYLES)}),
        encoding="utf-8",
    )
    (artifact_dir / "metadata.json").write_text(
        json.dumps(
            {
                "version": "v0-smoke",
                "backbone": "efficientnet_b0",
                "input_size": list(INPUT_SIZE),
            }
        ),
        encoding="utf-8",
    )
    return artifact_dir


def test_explain_returns_base64_png_at_preprocessed_size(tmp_path: Path) -> None:
    artifact_dir = _write_artifact(tmp_path)
    classifier = Classifier.load(artifact_dir)

    rng = np.random.default_rng(seed=0)
    pixels = rng.integers(0, 256, size=(INPUT_SIZE[1], INPUT_SIZE[0], 3), dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    output = classifier.predict(image, top_k=3)

    generator = GradCAMGenerator(classifier, target_layer_for_efficientnet)
    result = generator.explain(
        input_tensor=output.input_tensor,
        target_class_index=0,
        original_size=output.preprocessed_size,
    )

    assert isinstance(result, HeatmapResult)
    assert result.width == output.preprocessed_size[0]
    assert result.height == output.preprocessed_size[1]

    decoded_bytes = base64.b64decode(result.image_b64)
    assert decoded_bytes.startswith(PNG_MAGIC)

    decoded = Image.open(io.BytesIO(decoded_bytes))
    decoded.load()
    assert decoded.format == "PNG"
    assert decoded.size == output.preprocessed_size
    assert decoded.mode == "RGB"
