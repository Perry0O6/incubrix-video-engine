"""FastAPI application factory for M7/M7.1/M8.0 API Layer."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.config import APISettings
from api.dependencies import build_container
from api.errors import register_exception_handlers
from api.idempotency import IdempotencyStore
from api.logging import configure_logging, request_id_ctx
from api.routes import (
    analysis_router,
    health_router,
    jobs_router,
    media_router,
    projects_router,
    renders_router,
    timeline_router,
    transcription_router,
)
from api.storage import ProjectStore, RenderStore
from shared.contracts import ErrorCode, ErrorDetail, ErrorEnvelope


class _PayloadTooLargeError(Exception):
    """Internal control-flow signal raised immediately when streaming body exceeds limit."""


class _RequestSizeLimitMiddleware:
    """Pure ASGI middleware enforcing route-specific byte limits without unbounded buffering.

    Ordinary routes use `max_request_bytes`; routes configured in `route_limits` (such as
    `("POST", "/api/v1/media/intake")`) use their dedicated cap (`max_upload_bytes`).
    Checks `Content-Length` upfront and wraps ASGI `receive` so chunked/streamed requests
    stop reading immediately on the first chunk that crosses the route's byte ceiling.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_request_bytes: int,
        route_limits: Mapping[tuple[str, str], int] | None = None,
    ) -> None:
        self._app = app
        self._default_max_bytes = max_request_bytes
        self._route_limits: dict[tuple[str, str], int] = (
            {(m.upper(), p.rstrip("/") or "/"): lim for (m, p), lim in route_limits.items()}
            if route_limits is not None
            else {}
        )

    def _limit_for_scope(self, scope: Scope) -> int:
        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", "/")).rstrip("/") or "/"
        return self._route_limits.get((method, path), self._default_max_bytes)

    def _error_response(self, status_code: int, detail: ErrorDetail) -> JSONResponse:
        cid = request_id_ctx.get()
        return JSONResponse(
            status_code=status_code,
            content=ErrorEnvelope(error=detail).model_dump(mode="json"),
            headers={"X-Request-ID": cid, "X-Correlation-Id": cid},
        )

    def _too_large_response(self, limit_bytes: int) -> JSONResponse:
        return self._error_response(
            413,
            ErrorDetail(
                code=ErrorCode.FILE_TOO_LARGE,
                message=f"Request body exceeds maximum allowed size of {limit_bytes} bytes.",
                retryable=False,
                details={"max_request_bytes": limit_bytes},
            ),
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        limit_bytes = self._limit_for_scope(scope)

        # 1. Inspect Content-Length header upfront if present (reject malformed or > limit)
        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers", ()))
        for name, val in raw_headers:
            if name.lower() == b"content-length":
                try:
                    declared = int(val.decode("ascii").strip())
                    if declared < 0:
                        raise ValueError("negative")
                except (UnicodeDecodeError, ValueError):
                    resp = self._error_response(
                        400,
                        ErrorDetail(
                            code=ErrorCode.INVALID_REQUEST,
                            message="Malformed Content-Length header.",
                            retryable=False,
                            details={"header": "Content-Length"},
                        ),
                    )
                    await resp(scope, receive, send)
                    return
                if declared > limit_bytes:
                    resp = self._too_large_response(limit_bytes)
                    await resp(scope, receive, send)
                    return

        # 2. Enforce strict byte ceiling while streaming chunks (supports chunked / no CL)
        bytes_received = 0
        response_started = False

        async def _bounded_receive() -> Message:
            nonlocal bytes_received
            message = await receive()
            if message["type"] == "http.request":
                chunk: bytes = message.get("body", b"")
                bytes_received += len(chunk)
                if bytes_received > limit_bytes:
                    raise _PayloadTooLargeError()
            return message

        async def _tracked_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self._app(scope, _bounded_receive, _tracked_send)
        except _PayloadTooLargeError:
            if not response_started:
                resp = self._too_large_response(limit_bytes)
                await resp(scope, receive, send)


class _RequestContextMiddleware(BaseHTTPMiddleware):
    """Assign correlation `X-Request-ID` and emit structured request completion logs."""

    def __init__(self, app: Any) -> None:
        super().__init__(app)
        self._logger = configure_logging()

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get("x-correlation-id") or request.headers.get("x-request-id")
        req_id = incoming.strip()[:64] if incoming and incoming.strip() else uuid.uuid4().hex
        token = request_id_ctx.set(req_id)
        t0 = time.monotonic()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Correlation-Id"] = req_id
            duration_ms = int((time.monotonic() - t0) * 1000)
            self._logger.info(
                "HTTP request completed",
                extra={
                    "request_id": req_id,
                    "correlation_id": req_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                },
            )
            return response
        finally:
            request_id_ctx.reset(token)


def create_app(
    settings: APISettings | None = None,
    *,
    project_store: ProjectStore | None = None,
    render_store: RenderStore | None = None,
    idempotency_store: IdempotencyStore | None = None,
    media_registry: Any | None = None,
    media_inspector: Any | None = None,
    media_normalizer: Any | None = None,
    audio_preparer: Any | None = None,
    transcription_provider: Any | None = None,
    prompt_provider: Any | None = None,
) -> FastAPI:
    """Create and configure a production-ready FastAPI instance preserving M7.1 behavior."""
    cfg = settings if settings is not None else APISettings()
    configure_logging(cfg.log_level)

    container = build_container(
        cfg,
        project_store=project_store,
        render_store=render_store,
        idempotency_store=idempotency_store,
        media_registry=media_registry,
        media_inspector=media_inspector,
        media_normalizer=media_normalizer,
        audio_preparer=audio_preparer,
        transcription_provider=transcription_provider,
        prompt_provider=prompt_provider,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger = configure_logging(cfg.log_level)
        logger.info(
            "Application startup complete",
            extra={
                "environment": cfg.environment,
                "storage_dir": str(cfg.storage_dir),
                "host": cfg.host,
                "port": cfg.port,
            },
        )
        try:
            yield
        finally:
            logger.info("Application shutdown initiated")
            container.close()
            logger.info("Application shutdown complete")

    app = FastAPI(
        title="IncuBrix Video Engine API",
        version="0.1.0",
        description=(
            "Deterministic, content-anchored prompt-based video editing engine API "
            "(M7/M8.0/M8.1). LLM orchestration (M8.2+) and distributed async workflow "
            "execution (M9) are explicitly deferred."
        ),
        lifespan=_lifespan,
    )
    app.state.container = container

    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Idempotency-Key", "X-Request-ID", "X-Correlation-Id"],
        )

    # LIFO order: _RequestContextMiddleware runs first (sets X-Request-ID),
    # then _RequestSizeLimitMiddleware enforces route-specific bounded streaming.
    app.add_middleware(
        _RequestSizeLimitMiddleware,
        max_request_bytes=cfg.max_request_bytes,
        route_limits={("POST", "/api/v1/media/intake"): cfg.max_upload_bytes},
    )
    app.add_middleware(_RequestContextMiddleware)

    register_exception_handlers(app)

    app.include_router(health_router)
    app.include_router(media_router)
    app.include_router(projects_router)
    app.include_router(analysis_router)
    app.include_router(timeline_router)
    app.include_router(renders_router)
    app.include_router(jobs_router)
    app.include_router(transcription_router)

    @app.get("/", include_in_schema=False)
    def _root() -> JSONResponse:
        """Root service discovery endpoint."""
        return JSONResponse(
            {
                "service": "incubrix-video-engine",
                "status": "ok",
                "environment": cfg.environment,
                "documentation": "/docs",
                "openapi": "/openapi.json",
                "health": "/api/v1/health",
                "readiness": "/api/v1/ready",
            }
        )

    @app.get("/api/v1/openapi.json", include_in_schema=False)
    def _openapi_v1() -> JSONResponse:
        """Serve OpenAPI 3.1 specification at /api/v1/openapi.json."""
        return JSONResponse(app.openapi())

    @app.get("/health", include_in_schema=False)
    def _root_health() -> JSONResponse:
        """Liveness alias for standard health checks."""
        return JSONResponse({"status": "ok", "environment": cfg.environment})

    @app.get("/ready", include_in_schema=False)
    def _root_ready() -> Response:
        """Readiness alias for standard readiness checks."""
        from api.routes.health import readiness

        return readiness(container)

    return app
