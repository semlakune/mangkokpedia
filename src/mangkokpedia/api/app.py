"""FastAPI application factory.

:func:`create_app` is the single entry point for building the runtime
API. It performs three things, in order, before returning the FastAPI
instance:

1. Configures structured JSON logging via
   :func:`mangkokpedia.api.logging.configure_logging`. This must run
   before anything else logs so the allow-list formatter and the PII
   drop filter are in place for the rest of startup.
2. Loads the on-disk taxonomy and description JSON via the codec and
   constructs the paired :class:`EducationService` and
   :class:`AtlasService`. Failure here is fatal: without these
   services the ``/styles`` and ``/styles/{style}`` endpoints cannot
   answer correctly, and the data layer is the source of truth for the
   eight canonical styles.
3. Attempts to load the classifier artifact from ``config.model_dir``
   when one is configured. This is the one fallible step the factory
   is permitted to swallow: per Requirement 11.2, if the artifact is
   missing or corrupt (or no model directory is configured at all) the
   service should still start so that ``/health`` can answer 503. The
   factory therefore catches :class:`ClassifierLoadError`, sets
   ``app.state.classifier = None``, and logs a structured warning. The
   route layer is responsible for surfacing the 503.

The factory also registers ``CORSMiddleware`` with the parsed allow-list
when one is configured (Requirement 11.5). When no origins are listed,
no middleware is registered at all; this is the safe default and
matches the empty-allow-list semantics expected by operators.

Route registration is intentionally deferred. Tasks 12.2 (``/health``),
13.1 (``/styles``), and 14.1 (``/classify``) call ``app.include_router``
on routers from ``mangkokpedia.api.routes.*`` once those modules land.
The factory is structured so that those follow-ups need only to add
``include_router`` calls; everything they read off ``app.state`` is
already in place after :func:`create_app` returns.

State surface
-------------

After :func:`create_app` returns, the following attributes are set on
``app.state``:

* ``config`` -- the originating :class:`AppConfig` instance, retained
  so follow-up middleware (rate limiting, request IDs) can read further
  fields without re-parsing the environment.
* ``education`` -- :class:`EducationService` instance.
* ``atlas`` -- :class:`AtlasService` instance.
* ``confidence_threshold`` -- ``float`` in ``[0.0, 1.0]``, the value
  the route reads once per request.
* ``classifier`` -- :class:`Classifier` or ``None``. ``None`` either
  when no ``model_dir`` is configured or when the artifact load failed
  during startup; the ``/health`` route uses this to decide between
  200 and 503 (Requirement 11.1, 11.2).
* ``model_version`` -- ``str | None``, the loaded classifier's version
  string. Mirrors ``classifier.model_version`` when the load
  succeeded; ``None`` otherwise. Stored separately so the ``/health``
  route does not have to dereference a possibly-``None`` classifier on
  every request.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from mangkokpedia.api.config import AppConfig, load_config
from mangkokpedia.api.education import services_from_codec
from mangkokpedia.api.logging import configure_logging
from mangkokpedia.api.routes import classify as classify_routes
from mangkokpedia.api.routes import health as health_routes
from mangkokpedia.api.routes import styles as styles_routes
from mangkokpedia.model.gradcam import (
    GradCAMGenerator,
    target_layer_for_efficientnet,
    target_layer_for_mobilenet_v3_small,
    target_layer_for_resnet50,
)
from mangkokpedia.model.predictor import Classifier, ClassifierLoadError
from torch import nn
from torchvision.models import EfficientNet, MobileNetV3, ResNet

__all__ = ("create_app",)


_logger = logging.getLogger(__name__)


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Build and return the runtime FastAPI application.

    Parameters
    ----------
    config:
        Pre-built :class:`AppConfig` instance. When ``None`` (the
        production path), the factory calls :func:`load_config` to read
        process environment variables. Tests pass an explicit instance
        so they can exercise the wiring without mutating ``os.environ``.

    Returns
    -------
    FastAPI
        Application with logging configured, CORS middleware
        conditionally registered, and ``app.state`` populated as
        described in the module docstring. Routes are registered by
        downstream tasks (12.2 / 13.1 / 14.1) via ``include_router``.

    Raises
    ------
    mangkokpedia.api.config.ConfigError
        Propagated unchanged from :func:`load_config` when an
        environment variable is unparseable or out of range. This is a
        hard startup failure (Requirement 3.5).
    mangkokpedia.data.codec.CodecError
        Propagated unchanged from the codec when the on-disk taxonomy
        or description files are malformed. The data layer is required
        for the service to function at all, so a codec failure is
        fatal (Requirement 7.6).
    """

    if config is None:
        # Auto-load .env dari repo root agar `uvicorn ... --factory`
        # tidak mewajibkan operator `set -a; source .env` dulu. Tidak
        # override variable yang sudah ada di shell.
        from mangkokpedia._dotenv import load_dotenv

        load_dotenv()
        config = load_config()

    configure_logging()

    education_service, atlas_service = services_from_codec(
        config.taxonomy_path, config.descriptions_path
    )

    app = FastAPI(
        title="Mangkokpedia API",
        version="0.1.0",
        # ``/docs`` is the FastAPI default; pinned here because
        # Requirement 11.4 names the path explicitly.
        docs_url="/docs",
    )

    # CORS middleware only when an allow-list is configured. With an
    # empty allow-list there is no origin we would let through, so the
    # safer default is to skip the middleware entirely; that way a
    # misconfigured deployment doesn't accidentally serve preflight
    # 200s for an empty list (Requirement 11.5).
    if config.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(config.cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
            allow_credentials=False,
        )

    classifier = _load_classifier_or_none(config)
    gradcam_generator = _build_gradcam_generator_or_none(classifier)

    # Project the validated config and constructed services onto
    # ``app.state``. Route handlers read these via ``request.app.state``
    # and never re-parse the environment.
    app.state.config = config
    app.state.education = education_service
    app.state.atlas = atlas_service
    app.state.confidence_threshold = config.confidence_threshold
    app.state.classifier = classifier
    app.state.gradcam_generator = gradcam_generator
    app.state.model_version = (
        classifier.model_version if classifier is not None else None
    )

    # ``GET /health`` (Requirement 11.1, 11.2). Task 12.2.
    app.include_router(health_routes.router)

    # ``GET /styles`` and ``GET /styles/{style}`` (Requirements 5.1,
    # 5.4, 6.1). Task 13.1.
    app.include_router(styles_routes.router)

    # ``POST /classify`` (Requirements 1.x, 2.x, 3.x, 4.6, 8.x, 11.3).
    # Task 14.1.
    app.include_router(classify_routes.router)

    return app


def _load_classifier_or_none(config: AppConfig) -> Classifier | None:
    """Attempt to warm-load the classifier from ``config.model_dir``.

    Returns ``None`` when no model directory is configured (the typical
    development case where the artifact has not been baked into the
    image yet). Per Requirement 11.2 the service must still start when
    the artifact is missing or corrupt so that ``/health`` can answer
    503; any :class:`ClassifierLoadError` is therefore demoted to a
    structured warning and ``None`` is returned. Other exceptions
    propagate so that genuinely unexpected failure modes (e.g., import
    errors in torch) crash startup loudly rather than masquerading as a
    missing artifact.
    """

    if config.model_dir is None:
        _logger.warning(
            "classifier_load_skipped: %s is unset; /health will report 503",
            "MANGKOKPEDIA_MODEL_DIR",
        )
        return None

    try:
        return Classifier.load(config.model_dir)
    except ClassifierLoadError as exc:
        _logger.warning(
            "classifier_load_failed: artifact_path=%s reason=%s",
            exc.artifact_path,
            exc.reason,
        )
        return None


def _build_gradcam_generator_or_none(
    classifier: Classifier | None,
) -> GradCAMGenerator | None:
    """Construct a :class:`GradCAMGenerator` paired with ``classifier``.

    The target-layer selector is chosen from the loaded backbone via
    ``isinstance`` against the torchvision class hierarchy:

    * :class:`torchvision.models.EfficientNet` ->
      :func:`mangkokpedia.model.gradcam.target_layer_for_efficientnet`
    * :class:`torchvision.models.ResNet` ->
      :func:`mangkokpedia.model.gradcam.target_layer_for_resnet50`
    * :class:`torchvision.models.MobileNetV3` ->
      :func:`mangkokpedia.model.gradcam.target_layer_for_mobilenet_v3_small`

    Returns ``None`` when no classifier is loaded, or when the loaded
    backbone is not one of the three supported families. The route
    layer treats ``None`` exactly like a runtime
    :class:`GradCAMUnavailableError`: the classification result is
    preserved and the response sets ``gradcam_image_b64=None`` and
    ``gradcam_error=True`` (Requirement 4.6).
    """

    if classifier is None:
        return None

    model = classifier.model
    selector: Callable[[nn.Module], nn.Module] | None = None
    if isinstance(model, EfficientNet):
        selector = target_layer_for_efficientnet
    elif isinstance(model, ResNet):
        selector = target_layer_for_resnet50
    elif isinstance(model, MobileNetV3):
        selector = target_layer_for_mobilenet_v3_small
    else:
        _logger.warning(
            "gradcam_generator_skipped: unsupported backbone class %s",
            type(model).__name__,
        )
        return None

    try:
        return GradCAMGenerator(classifier, selector)
    except Exception:  # noqa: BLE001 - degrade to "no heatmap" on any setup failure
        _logger.exception("gradcam_generator_init_failed")
        return None
