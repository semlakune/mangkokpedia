"""GradCAM_Generator — produces a Grad-CAM heatmap PNG for a single
classification, encapsulating target-layer selection per backbone and the
two well-known failure modes of the Grad-CAM pass.

The generator is the second half of the inference path: ``Classifier.predict``
hands back the preprocessed ``input_tensor`` and the predicted class index;
``GradCAMGenerator.explain`` runs the gradient-based CAM against the
classifier's chosen target layer, composites the heatmap onto the
preprocessed image, and returns a base64-encoded PNG plus its dimensions.

Public surface (per design's "GradCAM_Generator" section):

* ``HeatmapResult`` — frozen dataclass holding the encoded PNG and its
  dimensions.
* ``GradCAMUnavailableError`` — raised on the two well-known failure
  modes (the activation hook captured no activation, or the backward pass
  produced NaN gradients). The route handler catches this at the boundary
  and emits the response with ``gradcam_image_b64=None`` and
  ``gradcam_error=True`` (Requirement 4.6).
* ``GradCAMGenerator`` — constructor takes the loaded
  :class:`~mangkokpedia.model.predictor.Classifier` and a
  ``target_layer_selector`` strategy that picks the convolutional layer
  to attribute against. Three module-level helpers
  (``target_layer_for_efficientnet``, ``target_layer_for_resnet50``,
  ``target_layer_for_mobilenet_v3_small``) implement the per-backbone
  choices fixed by the design.

The generator deliberately does **not** catch generic ``Exception`` inside
``explain``: only the two named conditions raise
``GradCAMUnavailableError``. Anything else propagates so unknown failures
are surfaced loudly during development and observability rather than
silently degrading to "no heatmap".
"""

from __future__ import annotations

import base64
import io
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn

from mangkokpedia.model.predictor import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    Classifier,
)

__all__ = (
    "HeatmapResult",
    "GradCAMUnavailableError",
    "GradCAMGenerator",
    "target_layer_for_efficientnet",
    "target_layer_for_resnet50",
    "target_layer_for_mobilenet_v3_small",
)


# --- Dataclasses -------------------------------------------------------------


@dataclass(frozen=True)
class HeatmapResult:
    """Output of :meth:`GradCAMGenerator.explain`.

    ``image_b64`` is the base64-encoded PNG (RGB, 8-bit per channel) of
    the heatmap composited onto the preprocessed image. ``width`` and
    ``height`` describe the encoded PNG's spatial size in pixels and
    always equal the ``original_size`` argument passed to ``explain``;
    in the runtime pipeline that is the classifier's
    ``preprocessed_size`` (the design pins this to 224x224 for the
    inference transform).
    """

    image_b64: str
    width: int
    height: int


# --- Errors ------------------------------------------------------------------


class GradCAMUnavailableError(Exception):
    """Raised by :meth:`GradCAMGenerator.explain` when the Grad-CAM pass
    cannot produce a heatmap for one of the two well-known reasons:

    * the forward hook on the target layer captured no activation
      (the target layer was not invoked during the model's forward
      pass — typically a misconfigured ``target_layer_selector``); or
    * the backward pass produced NaN gradients (or the resulting CAM
      is entirely NaN), which would otherwise propagate as garbage
      pixels in the encoded PNG.

    The route handler catches this at the boundary and emits the
    classification response with ``gradcam_image_b64=None`` and
    ``gradcam_error=True`` per Requirement 4.6.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


# --- Target-layer helpers ----------------------------------------------------


def target_layer_for_efficientnet(model: nn.Module) -> nn.Module:
    """Return the Grad-CAM target layer for an EfficientNet-B0 backbone.

    Picks ``model.features[-1]`` — the final convolutional block of the
    feature extractor, which is the canonical Grad-CAM target for
    EfficientNet variants.
    """

    return model.features[-1]


def target_layer_for_resnet50(model: nn.Module) -> nn.Module:
    """Return the Grad-CAM target layer for a ResNet-50 backbone.

    Picks ``model.layer4[-1]`` — the last Bottleneck block in the deepest
    residual stage, the canonical Grad-CAM target for ResNet-style
    architectures.
    """

    return model.layer4[-1]


def target_layer_for_mobilenet_v3_small(model: nn.Module) -> nn.Module:
    """Return the Grad-CAM target layer for a MobileNetV3-Small backbone.

    Picks ``model.features[-1]`` — the final inverted-residual block,
    matching the EfficientNet convention for ``features``-shaped
    backbones.
    """

    return model.features[-1]


# --- Generator ---------------------------------------------------------------


_ImageNetMean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_ImageNetStd = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


class GradCAMGenerator:
    """Produce a Grad-CAM heatmap PNG for a single classification.

    Parameters
    ----------
    classifier:
        Loaded :class:`~mangkokpedia.model.predictor.Classifier`. The
        generator reads ``classifier.model`` once at construction time
        to register the Grad-CAM hooks on the chosen target layer; it
        does not retain a reference to the classifier itself.
    target_layer_selector:
        Strategy that maps the underlying ``nn.Module`` to its Grad-CAM
        target layer (e.g. :func:`target_layer_for_efficientnet`). The
        selector is invoked once at construction time so the generator
        does not need to know the backbone identifier and so a
        misconfigured selector fails fast rather than on the first
        ``explain`` call.
    """

    def __init__(
        self,
        classifier: Classifier,
        target_layer_selector: Callable[[nn.Module], nn.Module],
    ) -> None:
        self._model = classifier.model
        self._target_layer = target_layer_selector(self._model)

    def explain(
        self,
        *,
        input_tensor: torch.Tensor,
        target_class_index: int,
        original_size: tuple[int, int],
    ) -> HeatmapResult:
        """Return a :class:`HeatmapResult` for the given prediction.

        Parameters
        ----------
        input_tensor:
            Preprocessed, ImageNet-normalized tensor of shape
            ``(1, 3, H, W)`` produced by ``Classifier.predict``. The
            generator denormalizes a copy of this tensor for the
            visualization base; the original is left untouched so the
            caller may continue to use it.
        target_class_index:
            Index into the model's logits for the class to attribute
            against. The route handler passes the index of the top-1
            prediction in the model's *artifact* (label-map) order; the
            ``Classifier`` already normalizes its public output to
            canonical order, but the index handed here must address the
            raw model output. Callers should derive it from the same
            forward they wish to explain.
        original_size:
            ``(width, height)`` of the encoded PNG. The CAM is upsampled
            to this size with bilinear interpolation before
            compositing. In the runtime pipeline this equals the
            classifier's ``preprocessed_size`` (224x224).

        Raises
        ------
        GradCAMUnavailableError
            When the activation hook captured no activation or when the
            backward pass produced NaN gradients (see class docstring).

        Notes
        -----
        Generic exceptions are intentionally not caught here. The route
        handler catches :class:`GradCAMUnavailableError` at the boundary
        per Requirement 4.6; anything else surfaces as a 500 so unknown
        failure modes are visible.
        """

        if input_tensor.dim() != 4 or input_tensor.shape[0] != 1 or input_tensor.shape[1] != 3:
            raise ValueError(
                f"input_tensor must have shape (1, 3, H, W); got {tuple(input_tensor.shape)}"
            )
        width, height = original_size
        if width <= 0 or height <= 0:
            raise ValueError(f"original_size must be positive; got {original_size}")

        targets = [ClassifierOutputTarget(int(target_class_index))]

        # ``GradCAM`` registers forward hooks on ``self._target_layer``
        # inside ``ActivationsAndGradients`` and removes them on context
        # exit. The hooks only fire if the target layer is invoked
        # during forward; that's how we detect the "hook-empty" failure
        # mode below.
        with GradCAM(model=self._model, target_layers=[self._target_layer]) as cam:
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

            if not cam.activations_and_grads.activations:
                raise GradCAMUnavailableError(
                    "Grad-CAM target layer hook captured no activation"
                )
            if not cam.activations_and_grads.gradients:
                raise GradCAMUnavailableError(
                    "Grad-CAM target layer hook captured no gradient"
                )
            for grad in cam.activations_and_grads.gradients:
                if torch.isnan(grad).any():
                    raise GradCAMUnavailableError(
                        "Grad-CAM backward pass produced NaN gradients"
                    )

        # ``grayscale_cam`` has shape (B, H, W); take batch element 0.
        cam_2d = grayscale_cam[0]
        if np.isnan(cam_2d).any():
            raise GradCAMUnavailableError(
                "Grad-CAM produced NaN values in the heatmap"
            )

        # Bilinear upsampling to ``original_size``. Even when the cam is
        # already at the target size (the default for the inference
        # pipeline), this normalization step keeps the API contract
        # crisp: the encoded PNG always equals ``original_size``.
        cam_tensor = torch.from_numpy(np.ascontiguousarray(cam_2d)).unsqueeze(0).unsqueeze(0)
        cam_resized = F.interpolate(
            cam_tensor.to(dtype=torch.float32),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        cam_upsampled = cam_resized.squeeze(0).squeeze(0).clamp(0.0, 1.0).numpy()

        # Build the visualization base by inverse-normalizing a copy of
        # the input tensor with ImageNet stats. We keep the operation
        # off the caller's tensor so the route handler's
        # ``del input_tensor`` works as expected.
        denorm = (
            input_tensor.detach().cpu().to(dtype=torch.float32) * _ImageNetStd
            + _ImageNetMean
        )
        denorm = denorm.clamp(0.0, 1.0).squeeze(0)  # 3xHxW
        base_chw = denorm.numpy()
        base_hwc = np.transpose(base_chw, (1, 2, 0))  # HxWx3 in [0, 1]

        # Match the visualization base to the requested output size so
        # ``show_cam_on_image`` can composite element-wise.
        if base_hwc.shape[:2] != (height, width):
            base_tensor = (
                torch.from_numpy(np.ascontiguousarray(base_hwc))
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            base_tensor = F.interpolate(
                base_tensor,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            base_hwc = (
                base_tensor.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy()
            )

        composite_uint8 = show_cam_on_image(
            np.ascontiguousarray(base_hwc, dtype=np.float32),
            np.ascontiguousarray(cam_upsampled, dtype=np.float32),
            use_rgb=True,
            colormap=cv2.COLORMAP_JET,
            image_weight=0.5,
        )

        # Encode PNG (RGB) → base64.
        buf = io.BytesIO()
        Image.fromarray(composite_uint8, mode="RGB").save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return HeatmapResult(image_b64=image_b64, width=width, height=height)
