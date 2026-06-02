"""``GET /health`` route.

Implements Requirements 11.1 and 11.2:

* When the classifier artifact has been loaded (``app.state.classifier``
  is non-``None``), the endpoint returns HTTP 200 with
  ``{"status": "ok", "model_version": <loaded version>}``.
* When the classifier is not loaded -- either because no model
  directory was configured at startup or because the artifact load
  failed -- the endpoint returns HTTP 503 with
  ``{"status": "unavailable", "model_version": null,
  "message": <explanation in Bahasa Indonesia>}``.

The route is intentionally read-only and side-effect-free. It does not
attempt to (re-)load the classifier; that is the factory's job at
startup. Operators rely on this endpoint being cheap and predictable
for liveness probes.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from mangkokpedia.api.schemas import HealthResponse

__all__ = ("router",)


router = APIRouter()


_UNAVAILABLE_MESSAGE = (
    "Model klasifikasi belum dimuat; layanan sementara tidak tersedia."
)
"""Bahasa Indonesia explanation surfaced in the 503 body.

The message names the broken invariant (the classifier model has not
been loaded) without leaking artifact paths or exception text. The
``/health`` endpoint is sometimes scraped by external monitors, so the
copy stays user-facing rather than operator-facing.
"""


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={
        200: {"model": HealthResponse},
        503: {"model": HealthResponse},
    },
)
def get_health(request: Request) -> JSONResponse:
    """Return the service's health status and the loaded model version.

    The classifier instance and its version string are read directly
    off ``request.app.state``; both attributes are populated by
    :func:`mangkokpedia.api.app.create_app`. ``app.state.classifier``
    is ``None`` whenever the artifact is not loaded, which is the
    single source of truth for the 200/503 split.
    """

    classifier = getattr(request.app.state, "classifier", None)
    model_version = getattr(request.app.state, "model_version", None)

    if classifier is None or model_version is None:
        body = HealthResponse(
            status="unavailable",
            model_version=None,
            message=_UNAVAILABLE_MESSAGE,
        )
        return JSONResponse(status_code=503, content=body.model_dump())

    body = HealthResponse(status="ok", model_version=model_version)
    return JSONResponse(status_code=200, content=body.model_dump())
