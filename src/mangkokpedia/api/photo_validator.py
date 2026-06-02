"""Photo validation chokepoint for ``POST /classify``.

This module is the single chokepoint for Requirement 2 of the Mangkokpedia
spec. It owns the validation order (FORMAT -> SIZE -> DECODABILITY ->
DIMENSIONS), maps each rule to a structured error type, and produces an
RGB-converted, in-memory ``PIL.Image.Image`` for downstream classification.

The validator never includes raw ``payload`` bytes (or any byte-derived
substring) in error messages, satisfying the privacy invariant from
Requirement 8.5. Filename and declared MIME type are intentionally ignored;
format detection comes exclusively from the decoded image header
(``Image.open(...).format``), matching Requirement 2.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from io import BytesIO

import pillow_heif
from PIL import Image, UnidentifiedImageError

# Register the HEIC/HEIF opener exactly once, at module import, so that the
# rest of the codebase can use the standard Pillow API for HEIC inputs.
pillow_heif.register_heif_opener()


__all__ = [
    "ALLOWED_FORMATS",
    "MAX_BYTES",
    "MIN_DIMENSION",
    "PhotoValidationError",
    "ValidatedPhoto",
    "ValidationRule",
    "validate_photo",
]


ALLOWED_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP", "HEIC"})
"""Decoded image formats accepted by the validator (Requirement 2.1)."""

MAX_BYTES: int = 5 * 1024 * 1024
"""Maximum payload size in bytes (5 MiB, Requirement 2.4)."""

MIN_DIMENSION: int = 224
"""Minimum width and height in pixels (Requirement 2.6)."""


class ValidationRule(str, Enum):
    """The four ordered validation rules from Requirement 2.2.

    The string values are stable identifiers exposed in error responses and
    structured logs. They are not user-facing copy.
    """

    FORMAT = "format"
    SIZE = "size"
    DECODABILITY = "decodability"
    DIMENSIONS = "dimensions"


class PhotoValidationError(Exception):
    """Raised by :func:`validate_photo` on the first failing rule.

    ``message`` is a Bahasa Indonesia string suitable for surfacing to the
    user. It must never include raw payload bytes, decoded pixel data, or
    user-supplied filenames.
    """

    def __init__(self, rule: ValidationRule, message: str) -> None:
        super().__init__(message)
        self.rule = rule
        self.message = message

    def __repr__(self) -> str:  # pragma: no cover - debug aid only
        return f"PhotoValidationError(rule={self.rule.value!r}, message={self.message!r})"


@dataclass(frozen=True)
class ValidatedPhoto:
    """Result of a successful validation pass.

    ``image`` is an RGB-converted ``PIL.Image.Image`` held in memory. Callers
    are responsible for releasing the reference once classification finishes
    (the route handler does this in a ``finally`` block).
    """

    image: Image.Image
    width: int
    height: int
    detected_format: str  # "JPEG" | "PNG" | "WEBP" | "HEIC"


def validate_photo(payload: bytes) -> ValidatedPhoto:
    """Validate an uploaded photo payload.

    Applies checks in the fixed order from Requirement 2.2 and stops at the
    first failure:

    1. **FORMAT** - ``Image.open`` succeeds and reports a format in
       :data:`ALLOWED_FORMATS`.
    2. **SIZE** - ``len(payload) <= MAX_BYTES``.
    3. **DECODABILITY** - the image data fully decodes (catches truncated
       or otherwise corrupt payloads that pass header inspection).
    4. **DIMENSIONS** - both width and height are at least
       :data:`MIN_DIMENSION`.

    Format detection inspects the decoded image header only; filename and
    declared MIME type are ignored.

    Parameters
    ----------
    payload:
        Raw bytes from the uploaded ``image`` multipart part.

    Returns
    -------
    ValidatedPhoto
        With an RGB-converted ``PIL.Image.Image`` plus its dimensions and
        detected format.

    Raises
    ------
    PhotoValidationError
        On the first failing check. ``rule`` identifies which check failed.
    """

    # --- Check 1: FORMAT --------------------------------------------------
    # Detect the format from the decoded image header. ``Image.open`` is
    # lazy: it reads only enough bytes to identify the format. We must NOT
    # call ``image.load()`` here, because that overlaps with the
    # DECODABILITY check (Requirement 2.2 mandates these are distinct
    # ordered steps and that SIZE is checked between them).
    format_probe: Image.Image | None = None
    try:
        format_probe = Image.open(BytesIO(payload))
        detected_format = format_probe.format
    except (UnidentifiedImageError, OSError, ValueError):
        # ``Image.open`` raises ``UnidentifiedImageError`` for unknown
        # formats; HEIC and other Pillow plugins occasionally raise
        # ``OSError`` or ``ValueError`` when the header is malformed. We
        # treat any failure to identify a format as a FORMAT rule failure
        # rather than DECODABILITY, because we never got far enough to
        # learn what the format claims to be.
        raise PhotoValidationError(
            ValidationRule.FORMAT,
            "Format gambar tidak dikenali. Gunakan JPEG, PNG, WebP, atau HEIC.",
        ) from None
    finally:
        # Release the probe reference promptly; ``image.load()`` was never
        # called so no decoded pixel buffer exists yet.
        if format_probe is not None:
            format_probe.close()

    if detected_format not in ALLOWED_FORMATS:
        raise PhotoValidationError(
            ValidationRule.FORMAT,
            "Format gambar tidak didukung. Gunakan JPEG, PNG, WebP, atau HEIC.",
        )

    # --- Check 2: SIZE ----------------------------------------------------
    if len(payload) > MAX_BYTES:
        raise PhotoValidationError(
            ValidationRule.SIZE,
            "Ukuran berkas melebihi batas 5 MiB.",
        )

    # --- Check 3: DECODABILITY -------------------------------------------
    # ``Image.open`` is reopened because ``verify()`` invalidates the image
    # for further use, and ``load()`` likewise consumes the underlying file
    # pointer. We use ``load()`` rather than ``verify()`` because we need
    # the decoded pixel buffer for the DIMENSIONS check and for the
    # downstream RGB conversion: catching a corrupt mid-stream here is
    # strictly more thorough than ``verify()``, which only checks the
    # header chunk structure.
    try:
        image = Image.open(BytesIO(payload))
        image.load()
    except Exception:
        # Any failure during full-pixel decode is a DECODABILITY failure,
        # not a FORMAT failure: the header was valid above but the body is
        # truncated or corrupt.
        raise PhotoValidationError(
            ValidationRule.DECODABILITY,
            "Berkas tidak dapat dibaca sebagai gambar yang valid.",
        ) from None

    # --- Check 4: DIMENSIONS ---------------------------------------------
    width, height = image.size
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        # Release the decoded buffer before raising so we hold no extra
        # reference past the route boundary's ``try/finally``.
        image.close()
        raise PhotoValidationError(
            ValidationRule.DIMENSIONS,
            "Dimensi gambar terlalu kecil. Lebar dan tinggi minimum adalah 224 piksel.",
        )

    # All checks passed. Convert to RGB once so the rest of the pipeline
    # (preprocessing, Grad-CAM compositing) can assume a 3-channel image.
    rgb_image = image.convert("RGB")
    if rgb_image is not image:
        image.close()

    return ValidatedPhoto(
        image=rgb_image,
        width=width,
        height=height,
        detected_format=detected_format,
    )
