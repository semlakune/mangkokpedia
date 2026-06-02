"""Build the discriminated ``ClassifyResponse`` / ``LowConfidenceResponse``
returned by ``POST /classify``.

This module is the single seam where the cross-field invariants from the
design's "API request/response schemas → Cross-field invariants" section
are enforced (Requirements 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 3.1, 3.2, 4.6,
5.5, 11.3). Pydantic field-level validation cannot express these
relationships, so the route handler delegates to
:func:`build_classify_response` rather than constructing the response
schemas directly.

Design notes
------------
* Tie-breaking. When two entries in ``distribution`` are exactly equal,
  the entry whose ``label_order`` style appears first in
  ``CANONICAL_STYLES`` (i.e. earlier in alphabetical order) wins. This
  matches the design's "Top-K is built by ``argsort`` over the
  probability vector (descending), so ties are broken by taxonomy
  index" rule. We implement it by sorting tuples of ``(-prob,
  canonical_index_of_style)`` rather than relying on the implicit
  stability of ``np.argsort``, because ``label_order`` is the *model*
  class-index order and is not guaranteed to coincide with
  ``CANONICAL_STYLES`` order.
* Education lookup. ``education_lookup`` is called once per top-3 entry
  to derive ``display_name`` and ``region`` (Requirement 1.5), and once
  more for the embedded ``education`` payload of a high-confidence
  response (Requirement 5.5). Passing a callable rather than a service
  instance keeps this function free of dependencies on the as-yet
  unbuilt ``EducationService``.
* Privacy. The function never receives or references the upload
  payload, the decoded ``PIL.Image``, or any tensor; it operates only
  on numbers, strings, and the already-prepared base64 Grad-CAM. This
  is what lets Requirement 8.5 hold without per-call cleanup here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ..data.codec import CANONICAL_STYLES, EducationRecord
from .schemas import (
    ClassifyResponse,
    EducationPayload,
    LowConfidenceResponse,
    StylePrediction,
)

__all__ = (
    "LOW_CONFIDENCE_MESSAGE",
    "build_classify_response",
)


LOW_CONFIDENCE_MESSAGE: str = (
    "Gambar ini sepertinya bukan mie ayam yang dapat kami kenali. "
    "Silakan coba foto lain."
)
"""Bahasa Indonesia copy returned in the ``message`` field of every
``LowConfidenceResponse``. Centralized here so the i18n surface is one
string the frontend can mirror or override; the wire contract still
treats this as a server-authored message (Requirement 3.1)."""


# Canonical-order index lookup. ``CANONICAL_STYLES`` is alphabetical, so
# this resolves the design's "ties are broken by taxonomy index" rule
# without re-deriving the order at every call site.
_CANONICAL_INDEX: dict[str, int] = {
    style: position for position, style in enumerate(CANONICAL_STYLES)
}


def build_classify_response(
    *,
    distribution: Sequence[float],
    label_order: Sequence[str],
    threshold: float,
    education_lookup: Callable[[str], EducationRecord],
    gradcam_b64: str | None,
    gradcam_error: bool,
    inference_ms: float,
    model_version: str,
) -> ClassifyResponse | LowConfidenceResponse:
    """Assemble the discriminated classify response.

    Parameters
    ----------
    distribution:
        Length-8 probability vector aligned with ``label_order``. The
        caller (the ``Classifier``) is responsible for ensuring it is a
        valid probability distribution per Requirement 1.2; this
        function does not re-normalize it.
    label_order:
        The classifier's index → canonical-style mapping, as loaded
        from ``label_map.json``. Length must equal ``len(distribution)``.
    threshold:
        Confidence threshold (``app.state.confidence_threshold``). A
        ``LowConfidenceResponse`` is returned iff
        ``top_3[0].confidence < threshold``.
    education_lookup:
        Callable resolving a canonical style id to its full
        ``EducationRecord``. Typically ``EducationService.get`` is
        passed here; tests pass a stub.
    gradcam_b64, gradcam_error:
        The Grad-CAM outcome from the route. The high-confidence branch
        forwards both verbatim (Requirement 4.6); the low-confidence
        branch ignores both (the schema omits the fields).
    inference_ms:
        Wall-clock forward-pass duration, already measured by the
        classifier. Passed straight through (Requirement 1.7).
    model_version:
        ``Classifier.model_version``. Same value the running process
        returns from ``GET /health`` (Requirement 11.3).

    Returns
    -------
    ClassifyResponse | LowConfidenceResponse
        High-confidence shape when the top-1 probability meets or
        exceeds ``threshold``; low-confidence shape otherwise.

    Raises
    ------
    ValueError
        If ``distribution`` and ``label_order`` have different lengths.
        Other invariants (probabilities in [0, 1], threshold in [0, 1],
        ``inference_ms >= 0``) are caught by Pydantic field validators
        on the returned schemas.
    """

    if len(distribution) != len(label_order):
        raise ValueError(
            "distribution and label_order must have the same length "
            f"(got {len(distribution)} vs {len(label_order)})"
        )

    # Build sortable tuples of (model_index, probability,
    # canonical_index). Sorting by (-probability, canonical_index)
    # produces the design's "descending confidence with taxonomy-index
    # tie-break" ordering deterministically, regardless of the model's
    # internal class-index order.
    indexed: list[tuple[int, float, int]] = []
    for model_index, style in enumerate(label_order):
        canonical_index = _CANONICAL_INDEX.get(style)
        if canonical_index is None:
            # Defensive: ``Classifier.load`` already cross-checks the
            # label map against ``CANONICAL_STYLES``, so this should be
            # unreachable from the route. Surfacing a clear error here
            # makes the seam explicit if someone wires up a stub
            # classifier with a wrong label map in tests.
            raise ValueError(
                f"label_order contains non-canonical style {style!r}"
            )
        indexed.append(
            (model_index, float(distribution[model_index]), canonical_index)
        )

    indexed.sort(key=lambda triple: (-triple[1], triple[2]))

    # The schema requires exactly 3 entries; ``label_order`` always has
    # 8 in production, so slicing is safe. Still, fail loudly if a
    # caller passes a vector shorter than 3.
    if len(indexed) < 3:
        raise ValueError(
            f"distribution must contain at least 3 entries, got {len(indexed)}"
        )

    top_3_predictions: list[StylePrediction] = []
    for model_index, probability, _canonical_index in indexed[:3]:
        style = label_order[model_index]
        record = education_lookup(style)
        top_3_predictions.append(
            StylePrediction(
                style=style,
                display_name=record.display_name,
                region=record.region,
                confidence=probability,
            )
        )

    top_prediction = top_3_predictions[0]

    # Low-confidence branch (Requirement 3.1, 3.2). The schema itself
    # omits ``predicted_style``, headline ``confidence``, ``education``,
    # and ``gradcam_image_b64``, so we don't need to scrub them here.
    if top_prediction.confidence < threshold:
        return LowConfidenceResponse(
            top_3=top_3_predictions,
            message=LOW_CONFIDENCE_MESSAGE,
            inference_ms=float(inference_ms),
            model_version=model_version,
        )

    # High-confidence branch. The embedded ``education`` payload is
    # rebuilt from the lookup result rather than reused from the top-3
    # call so that Pydantic re-validates the field constraints (e.g.
    # ``key_features`` length 3..8) at the response boundary.
    predicted_record = education_lookup(top_prediction.style)
    education_payload = EducationPayload(
        style=predicted_record.style,
        display_name=predicted_record.display_name,
        region=predicted_record.region,
        description=predicted_record.description,
        key_features=list(predicted_record.key_features),
        history=predicted_record.history,
        where_to_find=predicted_record.where_to_find,
        sample_photo_url=predicted_record.sample_photo_url,
    )

    return ClassifyResponse(
        predicted_style=top_prediction.style,
        confidence=top_prediction.confidence,
        top_3=top_3_predictions,
        education=education_payload,
        gradcam_image_b64=gradcam_b64,
        gradcam_error=gradcam_error,
        inference_ms=float(inference_ms),
        model_version=model_version,
    )
