"""Structured JSON logging with per-request correlation IDs (no sensitive payload logging)."""

from __future__ import annotations

import contextvars
import datetime
import json
import logging
from typing import Any

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class JsonLogFormatter(logging.Formatter):
    """Emit structured single-line JSON log records without sensitive request bodies."""

    def format(self, record: logging.LogRecord) -> str:
        cid = getattr(record, "request_id", request_id_ctx.get())
        payload: dict[str, Any] = {
            "timestamp": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": cid,
            "correlation_id": getattr(record, "correlation_id", cid),
            "message": record.getMessage(),
        }
        for key in ("method", "path", "status_code", "duration_ms", "error_code"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        if record.exc_info:
            payload["exception_type"] = (
                record.exc_info[0].__name__ if record.exc_info[0] is not None else "Exception"
            )
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure the `incubrix.api` structured JSON logger."""
    logger = logging.getLogger("incubrix.api")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(isinstance(h.formatter, JsonLogFormatter) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger
