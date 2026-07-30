"""Privacy-preserving request context, JSON logging, and in-memory metrics."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from contextvars import ContextVar
from datetime import UTC, datetime
from threading import Lock

_request_id: ContextVar[str] = ContextVar("request_id", default="-")
_LOG_FIELDS = (
    "request_id",
    "method",
    "route",
    "status_code",
    "duration_ms",
    "error_type",
    "retry_count",
    "provider_http_status",
    "provider_category",
    "provider_error_type",
    "provider_error_code",
    "rate_limit_scope",
    "retry_after_seconds",
    "retry_after_hint_seconds",
)


def set_request_id(value: str) -> object:
    """Set the request ID and return a token suitable for ``reset_request_id``."""

    return _request_id.set(value)


def reset_request_id(token: object) -> None:
    """Restore the request context after an HTTP request finishes."""

    _request_id.reset(token)  # type: ignore[arg-type]


def current_request_id() -> str:
    """Return the active request ID, or ``-`` for non-HTTP batch runs."""

    return _request_id.get()


class JsonLogFormatter(logging.Formatter):
    """Serialize a small allowlist of operational fields as one JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for field_name in _LOG_FIELDS:
            value = getattr(record, field_name, None)
            if value is not None:
                payload[field_name] = value
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_json_logging(level: str) -> None:
    """Configure the application logger without enabling request/body logging."""

    logger = logging.getLogger("outreach_agent")
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False


class MetricsRegistry:
    """A process-local Prometheus text registry with bounded label cardinality."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._http_count: defaultdict[tuple[str, str, str], int] = defaultdict(int)
        self._http_duration: defaultdict[tuple[str, str, str], float] = defaultdict(float)
        self._llm_count: defaultdict[tuple[str, str, str], int] = defaultdict(int)
        self._llm_duration: defaultdict[tuple[str, str, str], float] = defaultdict(float)
        self._llm_retries: defaultdict[tuple[str, str], int] = defaultdict(int)
        self._llm_input_tokens: defaultdict[tuple[str, str], int] = defaultdict(int)
        self._llm_output_tokens: defaultdict[tuple[str, str], int] = defaultdict(int)

    def observe_http(
        self,
        *,
        method: str,
        route: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        """Record one HTTP response without user- or payload-derived labels."""

        key = (method, route, str(status_code))
        with self._lock:
            self._http_count[key] += 1
            self._http_duration[key] += duration_seconds

    def observe_llm(
        self,
        *,
        provider: str,
        model: str,
        status: str,
        duration_seconds: float,
        retry_count: int = 0,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        """Record one provider operation and its safe operational metadata."""

        operation_key = (provider, model, status)
        provider_key = (provider, model)
        with self._lock:
            self._llm_count[operation_key] += 1
            self._llm_duration[operation_key] += duration_seconds
            self._llm_retries[provider_key] += retry_count
            self._llm_input_tokens[provider_key] += input_tokens or 0
            self._llm_output_tokens[provider_key] += output_tokens or 0

    def render_prometheus(self) -> str:
        """Render a stable Prometheus exposition without contact-data labels."""

        lines = [
            "# HELP outreach_http_requests_total HTTP responses by route and status.",
            "# TYPE outreach_http_requests_total counter",
        ]
        with self._lock:
            for key in sorted(self._http_count):
                method, route, status = key
                labels = _labels(method=method, route=route, status=status)
                lines.append(f"outreach_http_requests_total{{{labels}}} {self._http_count[key]}")
            lines.extend(
                [
                    "# HELP outreach_http_request_duration_seconds HTTP response duration.",
                    "# TYPE outreach_http_request_duration_seconds summary",
                ]
            )
            for key in sorted(self._http_duration):
                method, route, status = key
                labels = _labels(method=method, route=route, status=status)
                lines.append(
                    "outreach_http_request_duration_seconds_sum"
                    f"{{{labels}}} {self._http_duration[key]:.6f}"
                )
                lines.append(
                    "outreach_http_request_duration_seconds_count"
                    f"{{{labels}}} {self._http_count[key]}"
                )
            lines.extend(
                [
                    "# HELP outreach_llm_requests_total LLM operations by safe outcome.",
                    "# TYPE outreach_llm_requests_total counter",
                ]
            )
            for key in sorted(self._llm_count):
                provider, model, status = key
                labels = _labels(provider=provider, model=model, status=status)
                lines.append(f"outreach_llm_requests_total{{{labels}}} {self._llm_count[key]}")
            lines.extend(
                [
                    "# HELP outreach_llm_request_duration_seconds LLM operation duration.",
                    "# TYPE outreach_llm_request_duration_seconds summary",
                ]
            )
            for key in sorted(self._llm_duration):
                provider, model, status = key
                labels = _labels(provider=provider, model=model, status=status)
                lines.append(
                    "outreach_llm_request_duration_seconds_sum"
                    f"{{{labels}}} {self._llm_duration[key]:.6f}"
                )
                lines.append(
                    "outreach_llm_request_duration_seconds_count"
                    f"{{{labels}}} {self._llm_count[key]}"
                )
            self._append_provider_counter(
                lines,
                "outreach_llm_retries_total",
                "Provider retries after the initial attempt.",
                self._llm_retries,
            )
            self._append_provider_counter(
                lines,
                "outreach_llm_input_tokens_total",
                "Provider-reported input tokens.",
                self._llm_input_tokens,
            )
            self._append_provider_counter(
                lines,
                "outreach_llm_output_tokens_total",
                "Provider-reported output tokens.",
                self._llm_output_tokens,
            )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _append_provider_counter(
        lines: list[str],
        metric_name: str,
        help_text: str,
        values: defaultdict[tuple[str, str], int],
    ) -> None:
        lines.append(f"# HELP {metric_name} {help_text}")
        lines.append(f"# TYPE {metric_name} counter")
        for provider_key in sorted(values):
            provider, model = provider_key
            labels = _labels(provider=provider, model=model)
            lines.append(f"{metric_name}{{{labels}}} {values[provider_key]}")


def _labels(**values: str) -> str:
    return ",".join(
        f'{key}="{value.replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"'
        for key, value in sorted(values.items())
    )
