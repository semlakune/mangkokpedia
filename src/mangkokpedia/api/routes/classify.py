"""``POST /classify`` route — request boundary for the inference path.

The route is the single owner of the upload bytes during their entire
in-memory lifetime (Property 14 / Requirement 8.4, 8.5). It enforces the
multipart shape (Requirement 1.9), delegates byte-level validation to
:func:`mangkokpedia.api.photo_validator.validate_photo`, runs the
classifier, branches on the confidence threshold, and either invokes
Grad-CAM (high-confidence path) or returns the low-confidence shape
(Requirement 3.1, 3.2). Response construction is delegated to
:func:`mangkokpedia.api.response_builder.build_classify_response` so
that the cross-field invariants (top-1 == top_3[0], education matches
predicted style, etc.) live in a single seam.

Reference release. The handler wraps its body in ``try/finally``. The
``finally`` block deletes the local references to the upload payload,
the decoded ``PIL.Image``, and the preprocessed ``torch.Tensor`` and
calls ``gc.collect()`` so a weakref-instrumented test (Property 14)
observes them as collected before the response is sent.

Error mapping. Two error surfaces share this route:

* Multipart shape errors (zero or multiple ``image`` parts) are
  detected before the validator runs and emit HTTP 400. The Classifier
  is never invoked for these (Requirement 1.9).
* :class:`PhotoValidationError` is mapped via :data:`_VALIDATION_TABLE`
  to (status, error code) pairs that match the design's error table:

  ====================  ====  ============================
  ``ValidationRule``    HTTP  Wire ``error`` code
  ====================  ====  ============================
  ``FORMAT``            415   ``unsupported_format``
  ``SIZE``              413   ``file_too_large``
  ``DECODABILITY``      422   ``undecodable_image``
  ``DIMENSIONS``        422   ``image_too_small``
  ====================  ====  ============================

Grad-CAM failure. :class:`GradCAMUnavailableError` is the one internal
error caught at this boundary (Requirement 4.6). The classification
result is preserved and the response sets ``gradcam_image_b64=None``
and ``gradcam_error=True``. When ``app.state.gradcam_generator`` is
``None`` (e.g. unknown backbone), the same shape is returned so the
frontend has a single failure mode to handle.
"""

from __future__ import annotations

import gc
import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from mangkokpedia.api.photo_validator import (
    PhotoValidationError,
    ValidationRule,
    validate_photo,
)
from mangkokpedia.api.response_builder import build_classify_response
from mangkokpedia.api.schemas import ApiErrorResponse
from mangkokpedia.model.gradcam import GradCAMUnavailableError

__all__ = ("router",)


router = APIRouter()
_logger = logging.getLogger(__name__)


# Maps the validator's internal rule to (HTTP status, wire error code).
# The Bahasa Indonesia ``message`` is taken verbatim from
# ``PhotoValidationError.message`` so a single source of truth (the
# validator) owns all user-facing copy.
_VALIDATION_TABLE: dict[ValidationRule, tuple[int, str]] = {
    ValidationRule.FORMAT: (415, "unsupported_format"),
    ValidationRule.SIZE: (413, "file_too_large"),
    ValidationRule.DECODABILITY: (422, "undecodable_image"),
    ValidationRule.DIMENSIONS: (422, "image_too_small"),
}

# Bahasa Indonesia copy for non-validator error surfaces. Centralized so
# tests can assert exact bodies when needed and so the i18n catalog
# stays in one place.
_MISSING_IMAGE_MESSAGE = (
    "Permintaan harus berisi tepat satu bagian multipart bernama 'image'."
)
_MULTIPLE_IMAGE_MESSAGE = (
    "Permintaan hanya boleh berisi satu bagian multipart bernama 'image'."
)
_SERVICE_UNAVAILABLE_MESSAGE = (
    "Model klasifikasi belum dimuat; layanan sementara tidak tersedia."
)
_CLASSIFIER_FAILURE_MESSAGE = (
    "Terjadi kegagalan internal pada model klasifikasi."
)


def _error_response(
    status_code: int,
    error: str,
    message: str,
    rule: str | None = None,
) -> JSONResponse:
    """Build a JSON :class:`ApiErrorResponse` body with the given status."""

    body = ApiErrorResponse(error=error, message=message, rule=rule)
    return JSONResponse(status_code=status_code, content=body.model_dump())


@router.post("/classify")
async def classify_photo(request: Request) -> JSONResponse:
    """Classify an uploaded photo into one of the eight Mie Ayam styles.

    See module docstring for the full pipeline. The handler reads the
    classifier, education service, confidence threshold, and Grad-CAM
    generator from ``request.app.state``, all populated by
    :func:`mangkokpedia.api.app.create_app`.
    """

    # Pre-declare the references released in ``finally`` so the cleanup
    # block never trips ``UnboundLocalError`` regardless of which step
    # raised.
    payload: bytes | None = None
    image: Any = None
    input_tensor: Any = None
    try:
        # ---- Step 1: enforce exactly one ``image`` multipart part ----
        # ``request.form()`` parses the multipart body lazily; any
        # malformed body (e.g. wrong content-type, empty body) raises.
        # We treat parse failure as "no image part" because the route's
        # contract is "one image part required" rather than "valid
        # multipart required" — surfacing 400 ``missing_image_part`` is
        # the right failure mode for both cases.
        try:
            form = await request.form()
        except Exception:  # noqa: BLE001 - parse failure becomes 400
            return _error_response(
                400, "missing_image_part", _MISSING_IMAGE_MESSAGE
            )

        image_parts = form.getlist("image")
        if len(image_parts) == 0:
            return _error_response(
                400, "missing_image_part", _MISSING_IMAGE_MESSAGE
            )
        if len(image_parts) > 1:
            return _error_response(
                400, "multiple_image_parts", _MULTIPLE_IMAGE_MESSAGE
            )

        # ---- Step 2: read the upload bytes ----
        image_part = image_parts[0]
        if hasattr(image_part, "read"):
            # Standard multipart file part (``UploadFile``).
            payload = await image_part.read()
        elif isinstance(image_part, str):
            # Plain string field named ``image`` — not a file. Treat as
            # a missing image part (the validator wouldn't be able to
            # produce a useful error for an arbitrary string).
            return _error_response(
                400, "missing_image_part", _MISSING_IMAGE_MESSAGE
            )
        else:  # pragma: no cover - defensive; FormData entries are file or str
            return _error_response(
                400, "missing_image_part", _MISSING_IMAGE_MESSAGE
            )

        # ---- Step 3: validate the photo (Requirement 2) ----
        try:
            validated = validate_photo(payload)
        except PhotoValidationError as exc:
            status_code, error_code = _VALIDATION_TABLE[exc.rule]
            return _error_response(
                status_code, error_code, exc.message, rule=exc.rule.value
            )

        image = validated.image

        # ---- Step 4: ensure classifier is loaded (Requirement 11.2) ----
        classifier = getattr(request.app.state, "classifier", None)
        if classifier is None:
            return _error_response(
                503, "service_unavailable", _SERVICE_UNAVAILABLE_MESSAGE
            )

        # ---- Step 5: run inference ----
        try:
            output = classifier.predict(image)
        except Exception:  # noqa: BLE001 - classifier failure → 500
            _logger.exception("classifier_failure")
            return _error_response(
                500, "classifier_failure", _CLASSIFIER_FAILURE_MESSAGE
            )

        input_tensor = output.input_tensor

        # ---- Step 6: branch on threshold and run Grad-CAM if needed ----
        threshold = float(
            getattr(request.app.state, "confidence_threshold", 0.5)
        )
        # ``probabilities`` is in canonical (CANONICAL_STYLES) order, so
        # we hand it together with ``classifier.label_order`` (which is
        # also canonical) into the response builder. The builder applies
        # its own canonical-index tie-break.
        distribution = [p.confidence for p in output.probabilities]
        label_order = list(classifier.label_order)

        # ``top_k[0]`` is the public, canonical-tie-broken top-1, but
        # ``GradCAMGenerator.explain`` addresses logits in the model's
        # *artifact* index space. Resolve the artifact index via the
        # classifier's private mapping; this is the single seam between
        # canonical-public output and artifact-internal indices.
        top_prediction = output.top_k[0]

        gradcam_b64: str | None = None
        gradcam_error = False

        if top_prediction.confidence >= threshold:
            generator = getattr(request.app.state, "gradcam_generator", None)
            if generator is None:
                # No generator configured (unknown backbone or init
                # failed at startup). Surface the same shape as a
                # runtime Grad-CAM failure (Requirement 4.6) so the
                # frontend has one failure mode to handle.
                gradcam_error = True
            else:
                artifact_label_order: tuple[str, ...] = getattr(
                    classifier,
                    "_artifact_label_order",
                    classifier.label_order,
                )
                try:
                    target_idx = artifact_label_order.index(
                        top_prediction.style
                    )
                except ValueError:
                    # Shouldn't happen — Classifier.load validates the
                    # label map against CANONICAL_STYLES — but if it
                    # does, degrade to "no heatmap" rather than 500.
                    _logger.warning(
                        "gradcam_target_index_not_found",
                        extra={"predicted_style": top_prediction.style},
                    )
                    gradcam_error = True
                else:
                    try:
                        heatmap = generator.explain(
                            input_tensor=input_tensor,
                            target_class_index=target_idx,
                            original_size=output.preprocessed_size,
                        )
                    except GradCAMUnavailableError as exc:
                        _logger.warning(
                            "gradcam_unavailable: %s", exc.reason
                        )
                        gradcam_b64 = None
                        gradcam_error = True
                    else:
                        gradcam_b64 = heatmap.image_b64
                        gradcam_error = False

        # ---- Step 7: assemble the discriminated response ----
        education_service = request.app.state.education
        body = build_classify_response(
            distribution=distribution,
            label_order=label_order,
            threshold=threshold,
            education_lookup=education_service.get,
            gradcam_b64=gradcam_b64,
            gradcam_error=gradcam_error,
            inference_ms=output.inference_ms,
            model_version=classifier.model_version,
        )
        return JSONResponse(status_code=200, content=body.model_dump())
    finally:
        # Release every reference this route held to the upload bytes
        # and any decoded data derived from them. Privacy invariants:
        #
        # * ``payload`` -- raw multipart bytes
        # * ``image``   -- decoded ``PIL.Image.Image``
        # * ``input_tensor`` -- preprocessed ``torch.Tensor``
        #
        # ``gc.collect()`` is for assertion-friendliness in Property 14
        # tests, not for memory pressure: weakrefs registered by the
        # tests resolve to ``None`` only after a collection pass.
        del payload
        del image
        del input_tensor
        gc.collect()
