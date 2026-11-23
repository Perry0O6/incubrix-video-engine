"""Versioned `/api/v1/` route modules for M7/M8.0/M8.1."""

from api.routes.analysis import router as analysis_router
from api.routes.health import router as health_router
from api.routes.media import router as media_router
from api.routes.projects import router as projects_router
from api.routes.renders import jobs_router
from api.routes.renders import router as renders_router
from api.routes.timeline import router as timeline_router
from api.routes.transcription import router as transcription_router

__all__ = [
    "analysis_router",
    "health_router",
    "jobs_router",
    "media_router",
    "projects_router",
    "renders_router",
    "timeline_router",
    "transcription_router",
]
