# IncuBrix Video Engine — Production Dockerfile
# Base image: Official Python 3.12 slim (Debian Bookworm)
FROM python:3.12-slim-bookworm

# Environment configuration
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    INCUBRIX_HOST=0.0.0.0 \
    INCUBRIX_PORT=8000 \
    INCUBRIX_STORAGE_DIR=/data/incubrix \
    INCUBRIX_ENVIRONMENT=production \
    INCUBRIX_LOG_LEVEL=INFO \
    INCUBRIX_REQUIRE_IDEMPOTENCY_KEY=true \
    INCUBRIX_STT_PROVIDER=mock \
    PATH="/app/.venv/bin:$PATH"

# Install essential system dependencies (FFmpeg for media processing, curl for healthchecks)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ffmpeg \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv from official binary image for fast, deterministic frozen dependency resolution
COPY --from=ghcr.io/astral-sh/uv:0.5.26 /uv /bin/uv

# Create dedicated non-root user and persistent storage directory
RUN useradd -m -u 1000 -s /bin/bash appuser && \
    mkdir -p /data/incubrix && \
    chown -R appuser:appuser /data/incubrix

WORKDIR /app

# Copy dependency specifications first for layer caching
COPY pyproject.toml uv.lock README.md openapi.yaml ./

# Install production service dependencies using frozen lockfile (excluding dev dependencies)
RUN uv sync --frozen --no-dev --extra service --no-install-project

# Copy application source code, schemas, and runtime resources
COPY src/ ./src/
COPY schemas/ ./schemas/
COPY scripts/ ./scripts/
COPY test_packs/ ./test_packs/

# Sync project installation into the virtual environment
RUN uv sync --frozen --no-dev --extra service && \
    chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose default HTTP port
EXPOSE 8000

# Declare persistent storage volume
VOLUME ["/data/incubrix"]

# Container healthcheck using liveness probe with dynamic PORT fallback
HEALTHCHECK --interval=10s --timeout=5s --start-period=5s --retries=3 \
    CMD sh -c "curl -f http://localhost:\${PORT:-\${INCUBRIX_PORT:-8000}}/api/v1/health || exit 1"

# Default startup command running Uvicorn ASGI server with dynamic PORT support
CMD ["sh", "-c", "exec uvicorn api.main:app --host ${INCUBRIX_HOST:-0.0.0.0} --port ${PORT:-${INCUBRIX_PORT:-8000}}"]
