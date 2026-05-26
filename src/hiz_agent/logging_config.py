"""Structured logging configuration."""

import json
import logging
import sys
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")


def new_trace_id() -> str:
    """Generate a new trace identifier."""
    return uuid.uuid4().hex


def set_trace_id(trace_id: str | None = None) -> str:
    """Set the current trace id and return it."""
    value = trace_id or new_trace_id()
    trace_id_var.set(value)
    return value


def get_trace_id() -> str:
    """Return the current trace id."""
    return trace_id_var.get()


class JsonFormatter(logging.Formatter):
    """Format log records as JSON for observability."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record to JSON."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": get_trace_id(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with JSON output on stderr."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())


def log_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    """Emit a structured log event."""
    logger.info(message, extra={"extra_fields": fields})
