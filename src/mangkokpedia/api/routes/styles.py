"""``GET /styles`` and ``GET /styles/{style}`` routes.

Implements Requirements 5.1, 5.4, and 6.1:

* ``GET /styles`` returns an :class:`AtlasListResponse` whose ``styles``
  list contains exactly eight :class:`AtlasEntryResponse` entries -- one
  per canonical ``Mie_Ayam_Style`` -- ordered alphabetically by style
  identifier (Requirement 6.1). The body is built from
  :meth:`AtlasService.list`, which already enforces the 280-character
  description cap and the 1..6 ``key_features`` count from
  Requirement 6.2.
* ``GET /styles/{style}`` returns a :class:`StyleDetailResponse` for any
  canonical style identifier, populated from
  :meth:`EducationService.get` (Requirement 5.1). The full education
  record (including ``history``, ``where_to_find``, and the multi-item
  ``key_features`` list) is surfaced so the Atlas detail view in the
  frontend can render the long-form Bahasa Indonesia content.
* When the path parameter does not match one of the canonical styles,
  :class:`UnknownStyleError` is mapped to HTTP 404 with the stable
  :class:`ApiErrorResponse` envelope ``{"error": "unknown_style",
  "message": "Gaya tidak dikenali", "rule": null}`` (Requirement 5.4).
  The handler accepts any string for the path parameter and lets the
  service decide -- this keeps the unknown-style path centralised in
  :class:`EducationService` rather than duplicating the canonical-list
  check inside the route.

The route is read-only. ``AtlasService`` and ``EducationService`` are
constructed once at startup by :func:`mangkokpedia.api.app.create_app`
and exposed on ``request.app.state``; the handlers do not perform any
I/O of their own.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from mangkokpedia.api.education import UnknownStyleError
from mangkokpedia.api.schemas import (
    ApiErrorResponse,
    AtlasEntryResponse,
    AtlasListResponse,
    StyleDetailResponse,
)

__all__ = ("router",)


router = APIRouter()


_UNKNOWN_STYLE_MESSAGE = "Gaya tidak dikenali"
"""Bahasa Indonesia explanation surfaced when ``{style}`` is unknown.

Kept short and free of the requested identifier so the response body
stays predictable for the frontend's 404 view, and so we never echo
arbitrary user input back into a JSON envelope.
"""


@router.get(
    "/styles",
    response_model=AtlasListResponse,
)
def list_styles(request: Request) -> AtlasListResponse:
    """Return the atlas list of all eight canonical styles.

    Reads :class:`mangkokpedia.api.atlas.AtlasService` from
    ``request.app.state.atlas`` and projects each
    :class:`mangkokpedia.api.atlas.AtlasEntry` onto its wire shape
    :class:`AtlasEntryResponse`. The atlas service guarantees ordering
    by canonical style id (Requirement 6.1) and the per-entry
    truncation rules (Requirement 6.2), so the route does no further
    massaging.
    """

    atlas = request.app.state.atlas
    entries = [
        AtlasEntryResponse(
            style=entry.style,
            display_name=entry.display_name,
            region=entry.region,
            description=entry.description,
            key_features=list(entry.key_features),
            sample_photo_url=entry.sample_photo_url,
        )
        for entry in atlas.list()
    ]
    return AtlasListResponse(styles=entries)


@router.get(
    "/styles/{style}",
    response_model=StyleDetailResponse,
    responses={
        200: {"model": StyleDetailResponse},
        404: {"model": ApiErrorResponse},
    },
)
def get_style(style: str, request: Request) -> JSONResponse:
    """Return the full education record for ``style`` or 404 when unknown.

    The path parameter is intentionally typed as ``str`` rather than the
    ``CANONICAL_STYLE_LITERAL`` union: FastAPI would otherwise convert
    an unknown style into a 422 validation error, which clashes with
    Requirement 5.4's explicit 404 contract. Instead, the handler
    forwards the raw identifier to :meth:`EducationService.get` and
    maps :class:`UnknownStyleError` to a 404 with the stable
    :class:`ApiErrorResponse` envelope.
    """

    education = request.app.state.education
    try:
        record = education.get(style)
    except UnknownStyleError:
        body = ApiErrorResponse(
            error="unknown_style",
            message=_UNKNOWN_STYLE_MESSAGE,
            rule=None,
        )
        return JSONResponse(status_code=404, content=body.model_dump())

    detail = StyleDetailResponse(
        style=record.style,
        display_name=record.display_name,
        region=record.region,
        description=record.description,
        key_features=list(record.key_features),
        history=record.history,
        where_to_find=record.where_to_find,
        sample_photo_url=record.sample_photo_url,
    )
    return JSONResponse(status_code=200, content=detail.model_dump())
