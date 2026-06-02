"""Wire schemas for the Mangkokpedia HTTP API.

These Pydantic v2 models pin the wire shape of every request/response that
crosses the FastAPI boundary. They are deliberately distinct from the
in-memory codec dataclasses (which model the on-disk JSON shape) so that
the on-disk format can evolve while the API stays stable.

Design reference: design.md → "Data Models → API request/response schemas".
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# The eight canonical Mie Ayam style identifiers. This `Literal` union is the
# single source of truth for the wire-level style id and is used by every
# response schema below.
CANONICAL_STYLE_LITERAL = Literal[
    "bakso",
    "bangka",
    "ceker",
    "jakarta_gerobak",
    "pangsit",
    "solo",
    "wonogiri",
    "yamin",
]


class StylePrediction(BaseModel):
    """A single (style, confidence) entry in the top-3 list."""

    model_config = ConfigDict(frozen=True)

    style: CANONICAL_STYLE_LITERAL
    display_name: str
    region: str
    confidence: float = Field(ge=0.0, le=1.0)


class EducationPayload(BaseModel):
    """The educational record embedded in a high-confidence classify response."""

    model_config = ConfigDict(frozen=True)

    style: CANONICAL_STYLE_LITERAL
    display_name: str
    region: str
    description: str = Field(min_length=1)
    key_features: list[str] = Field(min_length=3, max_length=8)
    history: str = Field(min_length=1)
    where_to_find: str = Field(min_length=1)
    sample_photo_url: str = Field(min_length=1)


class ClassifyResponse(BaseModel):
    """High-confidence classify response (top-1 confidence >= threshold)."""

    model_config = ConfigDict(frozen=True)

    predicted_style: CANONICAL_STYLE_LITERAL
    confidence: float = Field(ge=0.0, le=1.0)
    top_3: list[StylePrediction] = Field(min_length=3, max_length=3)
    education: EducationPayload
    gradcam_image_b64: str | None
    gradcam_error: bool = False
    inference_ms: float = Field(ge=0.0)
    model_version: str = Field(min_length=1)
    low_confidence: Literal[False] = False


class LowConfidenceResponse(BaseModel):
    """Out-of-distribution / low-confidence classify response."""

    model_config = ConfigDict(frozen=True)

    low_confidence: Literal[True] = True
    top_3: list[StylePrediction] = Field(min_length=3, max_length=3)
    message: str = Field(min_length=1)  # Bahasa Indonesia
    inference_ms: float = Field(ge=0.0)
    model_version: str = Field(min_length=1)


class StyleDetailResponse(EducationPayload):
    """Response shape for `GET /styles/{style_id}` — same fields as EducationPayload."""

    pass


class AtlasEntryResponse(BaseModel):
    """A single entry in the atlas list response."""

    model_config = ConfigDict(frozen=True)

    style: CANONICAL_STYLE_LITERAL
    display_name: str
    region: str
    description: str = Field(min_length=1, max_length=280)
    key_features: list[str] = Field(min_length=1, max_length=6)
    sample_photo_url: str = Field(min_length=1)


class AtlasListResponse(BaseModel):
    """Response shape for `GET /atlas` — exactly 8 atlas entries."""

    model_config = ConfigDict(frozen=True)

    styles: list[AtlasEntryResponse] = Field(min_length=8, max_length=8)


class HealthResponse(BaseModel):
    """Response shape for `GET /health`.

    The optional ``message`` field carries a short human-readable
    explanation when the service is unavailable (e.g., classifier
    artifact not loaded). It is ``None`` for healthy 200 responses so
    the wire shape stays minimal in the steady state. Surfaced in the
    503 body to satisfy Requirement 11.2's "identifies that the model
    is not loaded" clause without a separate error envelope.
    """

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "unavailable"]
    model_version: str | None  # None only when status == "unavailable"
    message: str | None = None  # Bahasa Indonesia, set on 503 only


class ApiErrorResponse(BaseModel):
    """Stable error envelope for every non-2xx API response."""

    model_config = ConfigDict(frozen=True)

    error: str  # short stable code, e.g. "unsupported_format"
    message: str  # Bahasa Indonesia, no PII
    rule: str | None = None  # set for validation errors
