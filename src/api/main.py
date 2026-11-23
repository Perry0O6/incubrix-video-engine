"""Application entrypoint for IncuBrix Video Engine FastAPI service."""

from __future__ import annotations

import uvicorn

from api.app import create_app
from api.config import APISettings

settings = APISettings()
app = create_app(settings)


def run() -> None:
    """Run production ASGI server using configured settings."""
    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        access_log=False,
    )


if __name__ == "__main__":
    run()
