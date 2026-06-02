"""HTTP route modules for the Mangkokpedia FastAPI service.

Each submodule exposes a single :class:`fastapi.APIRouter` named
``router`` that is mounted by :func:`mangkokpedia.api.app.create_app`.
Routes do not own application state; they read the services and
artifacts populated on ``app.state`` by the factory.
"""
