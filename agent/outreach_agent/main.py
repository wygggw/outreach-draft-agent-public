"""FastAPI application factory and HTTP error mapping."""

import json
import logging
import re
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic
from typing import Annotated, cast
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import ValidationError

from outreach_agent.config import Settings
from outreach_agent.demo_data import demo_files, demo_payload
from outreach_agent.llm import (
    FakeLLM,
    InvalidLLMOutputError,
    LLMClient,
    LLMProviderError,
    LLMTimeoutError,
)
from outreach_agent.materials import MaterialError, extract_uploads
from outreach_agent.observability import (
    MetricsRegistry,
    configure_json_logging,
    current_request_id,
    reset_request_id,
    set_request_id,
)
from outreach_agent.openai_compatible import OpenAICompatibleLLM
from outreach_agent.prompt_builder import PromptExperimentVariant
from outreach_agent.research import (
    DisabledResearchClient,
    ResearchClient,
    ResearchError,
    TavilyResearchClient,
)
from outreach_agent.schemas import (
    ExtractedMaterialResponse,
    HealthResponse,
    MaterialExtractionResponse,
    OutreachPreflightResponse,
    OutreachRequest,
    OutreachResponse,
    ReferenceMaterial,
    ResearchPreviewRequest,
    ResearchPreviewResponse,
    ResearchStatusResponse,
)
from outreach_agent.service import OutreachService, build_outreach_preflight

DEMO_HTML_PATH = Path(__file__).parent / "static" / "demo.html"
LOGGER = logging.getLogger("outreach_agent")
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


def _log_llm_error(event: str, error: LLMProviderError) -> None:
    """Log only allowlisted provider diagnostics, never raw provider text."""

    diagnostics = error.diagnostics
    fields = {
        "request_id": current_request_id(),
        "error_type": type(error).__name__,
        "retry_count": error.retry_count,
        "provider_http_status": diagnostics.get("http_status"),
        "provider_category": diagnostics.get("category"),
        "provider_error_type": diagnostics.get("provider_error_type"),
        "provider_error_code": diagnostics.get("provider_error_code"),
        "rate_limit_scope": diagnostics.get("rate_limit_scope"),
        "retry_after_seconds": diagnostics.get("retry_after_seconds"),
        "retry_after_hint_seconds": diagnostics.get("retry_after_hint_seconds"),
    }
    LOGGER.warning(
        event,
        extra={key: value for key, value in fields.items() if value is not None},
    )


def build_default_client(settings: Settings) -> LLMClient:
    """Build the configured provider without embedding provider logic in routes."""

    if settings.llm_provider == "fake":
        return FakeLLM(model=settings.llm_model)

    if settings.llm_base_url is None:
        raise RuntimeError("LLM_BASE_URL is required when LLM_PROVIDER=openai_compatible.")

    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key is not None else None
    return OpenAICompatibleLLM(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=api_key,
        api_mode=settings.llm_api_mode,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        retry_backoff_base_seconds=settings.llm_retry_backoff_base_seconds,
        retry_backoff_max_seconds=settings.llm_retry_backoff_max_seconds,
        json_mode=settings.llm_json_mode,
        json_schema_mode=settings.llm_json_schema_mode,
        embed_schema_in_prompt=settings.llm_embed_schema_in_prompt,
        max_output_tokens=settings.llm_max_output_tokens,
        temperature=settings.llm_temperature,
        store=settings.llm_store,
        reasoning_effort=settings.llm_reasoning_effort,
    )


def build_research_client(settings: Settings) -> ResearchClient:
    """Build an optional approved public-search provider."""

    if settings.research_provider == "disabled":
        return DisabledResearchClient()
    api_key = (
        settings.research_api_key.get_secret_value()
        if settings.research_api_key is not None
        else ""
    )
    return TavilyResearchClient(
        api_key=api_key,
        timeout_seconds=settings.research_timeout_seconds,
        max_results=settings.research_max_results,
    )


def create_app(
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    research_client: ResearchClient | None = None,
) -> FastAPI:
    """Create an app; tests can inject a deterministic client behavior."""

    app_settings = settings or Settings()
    configure_json_logging(app_settings.app_log_level)
    metrics = MetricsRegistry()
    prompt_variant = {
        "r35": PromptExperimentVariant.R35,
        "r35c": PromptExperimentVariant.R35C,
    }.get(app_settings.outreach_prompt_variant)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.outreach_service = OutreachService(
            llm_client or build_default_client(app_settings),
            metrics,
            prompt_variant=prompt_variant,
        )
        application.state.research_client = research_client or build_research_client(app_settings)
        yield

    application = FastAPI(
        title=app_settings.app_name,
        version="0.3.0",
        lifespan=lifespan,
        docs_url="/docs" if app_settings.app_enable_docs else None,
        redoc_url="/redoc" if app_settings.app_enable_docs else None,
        openapi_url="/openapi.json" if app_settings.app_enable_docs else None,
    )

    def error_response(
        *,
        status_code: int,
        code: str,
        message: str,
        details: list[dict[str, object]] | None = None,
    ) -> JSONResponse:
        error: dict[str, object] = {
            "code": code,
            "message": message,
            "request_id": current_request_id(),
        }
        if details is not None:
            error["details"] = details
        return JSONResponse(status_code=status_code, content={"error": error})

    @application.middleware("http")
    async def request_boundary(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id_header = request.headers.get("X-Request-ID", "")
        request_id = (
            request_id_header if REQUEST_ID_PATTERN.fullmatch(request_id_header) else uuid4().hex
        )
        context_token = set_request_id(request_id)
        started_at = monotonic()
        status_code = 500
        route = _safe_route(request)
        try:
            if _requires_api_key(request.url.path, app_settings):
                supplied_api_key = request.headers.get("X-API-Key", "")
                configured_api_key = (
                    app_settings.app_api_key.get_secret_value()
                    if app_settings.app_api_key is not None
                    else ""
                )
                if not supplied_api_key or not secrets.compare_digest(
                    supplied_api_key,
                    configured_api_key,
                ):
                    auth_response = error_response(
                        status_code=401,
                        code="authentication_required",
                        message="A valid API key is required.",
                    )
                    auth_response.headers["WWW-Authenticate"] = "ApiKey"
                    auth_response.headers["X-Request-ID"] = request_id
                    status_code = auth_response.status_code
                    return auth_response

            if request.method in {"POST", "PUT", "PATCH"}:
                content_length = request.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        announced_size = int(content_length)
                    except ValueError:
                        response = error_response(
                            status_code=400,
                            code="invalid_content_length",
                            message="Content-Length must be a non-negative integer.",
                        )
                        response.headers["X-Request-ID"] = request_id
                        status_code = response.status_code
                        return response
                    if announced_size < 0:
                        response = error_response(
                            status_code=400,
                            code="invalid_content_length",
                            message="Content-Length must be a non-negative integer.",
                        )
                        response.headers["X-Request-ID"] = request_id
                        status_code = response.status_code
                        return response
                    if announced_size > app_settings.app_max_request_bytes:
                        response = error_response(
                            status_code=413,
                            code="request_too_large",
                            message="The request body exceeds the configured size limit.",
                        )
                        response.headers["X-Request-ID"] = request_id
                        status_code = response.status_code
                        return response
                body = await request.body()
                if len(body) > app_settings.app_max_request_bytes:
                    response = error_response(
                        status_code=413,
                        code="request_too_large",
                        message="The request body exceeds the configured size limit.",
                    )
                    response.headers["X-Request-ID"] = request_id
                    status_code = response.status_code
                    return response

            downstream_response = await call_next(request)
            status_code = downstream_response.status_code
            route = _safe_route(request)
            downstream_response.headers["X-Request-ID"] = request_id
            return downstream_response
        except Exception as error:  # noqa: BLE001 - final privacy-safe HTTP boundary
            LOGGER.error(
                "unhandled_exception",
                extra={
                    "request_id": request_id,
                    "error_type": type(error).__name__,
                },
            )
            status_code = 500
            failure_response = error_response(
                status_code=500,
                code="internal_error",
                message="The service could not complete the request.",
            )
            failure_response.headers["X-Request-ID"] = request_id
            return failure_response
        finally:
            duration_seconds = monotonic() - started_at
            metrics.observe_http(
                method=request.method,
                route=route,
                status_code=status_code,
                duration_seconds=duration_seconds,
            )
            LOGGER.info(
                "http_request",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "route": route,
                    "status_code": status_code,
                    "duration_ms": round(duration_seconds * 1_000),
                },
            )
            reset_request_id(context_token)

    @application.exception_handler(LLMTimeoutError)
    async def handle_llm_timeout(_request: Request, error: LLMTimeoutError) -> JSONResponse:
        _log_llm_error("llm_timeout", error)
        return error_response(
            status_code=504,
            code="llm_timeout",
            message="The language model did not respond before the deadline.",
        )

    @application.exception_handler(InvalidLLMOutputError)
    async def handle_invalid_output(
        _request: Request, error: InvalidLLMOutputError
    ) -> JSONResponse:
        _log_llm_error("invalid_llm_output", error)
        return error_response(
            status_code=502,
            code="invalid_llm_output",
            message="The language model returned an unusable result.",
        )

    @application.exception_handler(LLMProviderError)
    async def handle_llm_failure(_request: Request, error: LLMProviderError) -> JSONResponse:
        _log_llm_error("llm_provider_failure", error)
        return error_response(
            status_code=502,
            code="llm_failure",
            message="The language model request failed.",
        )

    @application.exception_handler(MaterialError)
    async def handle_material_error(_request: Request, error: MaterialError) -> JSONResponse:
        return error_response(
            status_code=error.status_code,
            code=error.code,
            message=error.message,
        )

    @application.exception_handler(RequestValidationError)
    async def handle_request_validation(
        _request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        details = [
            {
                "type": item.get("type", "validation_error"),
                "location": [str(part) for part in item.get("loc", ())],
                "message": item.get("msg", "Invalid request value."),
            }
            for item in error.errors()
        ]
        return error_response(
            status_code=422,
            code="validation_error",
            message="The request did not match the API contract.",
            details=details,
        )

    @application.exception_handler(HTTPException)
    async def handle_http_exception(
        _request: Request,
        error: HTTPException,
    ) -> JSONResponse:
        message = error.detail if isinstance(error.detail, str) else "HTTP request failed."
        return error_response(
            status_code=error.status_code,
            code="http_error",
            message=message,
        )

    def get_service(request: Request) -> OutreachService:
        return cast(OutreachService, request.app.state.outreach_service)

    def get_research_client(request: Request) -> ResearchClient:
        return cast(ResearchClient, request.app.state.research_client)

    def parse_multipart_payload(payload: str) -> OutreachRequest:
        try:
            raw_payload = json.loads(payload)
            return OutreachRequest.model_validate(raw_payload)
        except (json.JSONDecodeError, ValidationError) as error:
            raise MaterialError(
                "invalid_payload",
                "The multipart payload must contain a valid OutreachRequest JSON object.",
                422,
            ) from error

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.get("/ready", response_model=HealthResponse)
    async def ready() -> HealthResponse:
        return HealthResponse(status="ready")

    if app_settings.app_enable_metrics:

        @application.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
        async def prometheus_metrics() -> PlainTextResponse:
            return PlainTextResponse(
                metrics.render_prometheus(),
                media_type="text/plain; version=0.0.4",
            )

    if app_settings.app_enable_demo:

        @application.get("/demo", response_class=HTMLResponse, include_in_schema=False)
        async def visual_demo() -> HTMLResponse:
            return HTMLResponse(DEMO_HTML_PATH.read_text(encoding="utf-8"))

        @application.get("/v1/demo/manifest", include_in_schema=False)
        async def demo_manifest() -> dict[str, object]:
            return {
                "payload": demo_payload(),
                "files": [
                    {
                        "filename": item.filename,
                        "media_type": item.media_type,
                        "description": item.description,
                        "url": f"/v1/demo/files/{item.filename}",
                    }
                    for item in demo_files()
                ],
            }

        @application.get("/v1/demo/files/{filename}", include_in_schema=False)
        async def demo_file(filename: str) -> Response:
            match = next((item for item in demo_files() if item.filename == filename), None)
            if match is None:
                raise HTTPException(status_code=404, detail="Demo file not found.")
            return Response(
                content=match.content,
                media_type=match.media_type,
                headers={"Content-Disposition": f'attachment; filename="{match.filename}"'},
            )

    @application.get("/v1/research/status", response_model=ResearchStatusResponse)
    async def research_status(
        client: Annotated[ResearchClient, Depends(get_research_client)],
    ) -> ResearchStatusResponse:
        return client.status()

    @application.post("/v1/research/preview", response_model=ResearchPreviewResponse)
    async def preview_public_research(
        payload: ResearchPreviewRequest,
        client: Annotated[ResearchClient, Depends(get_research_client)],
    ) -> ResearchPreviewResponse:
        try:
            return await client.preview(payload)
        except ResearchError as error:
            raise HTTPException(status_code=error.status_code, detail=error.message) from error

    @application.post("/v1/outreach/generate", response_model=OutreachResponse)
    async def generate_outreach(
        payload: OutreachRequest,
        service: Annotated[OutreachService, Depends(get_service)],
    ) -> OutreachResponse:
        return await service.generate(payload)

    @application.post(
        "/v1/outreach/preflight",
        response_model=OutreachPreflightResponse,
    )
    async def preflight_outreach(
        payload: OutreachRequest,
    ) -> OutreachPreflightResponse:
        return build_outreach_preflight(payload)

    @application.post(
        "/v1/materials/extract",
        response_model=MaterialExtractionResponse,
    )
    async def extract_reference_materials(
        files: Annotated[list[UploadFile], File(description="One to five reference files")],
    ) -> MaterialExtractionResponse:
        extracted = await extract_uploads(files)
        return MaterialExtractionResponse(
            materials=[
                ExtractedMaterialResponse(
                    filename=item.filename,
                    format=item.format,
                    media_type=item.media_type,
                    character_count=item.character_count,
                    content=item.content,
                )
                for item in extracted
            ],
            total_character_count=sum(item.character_count for item in extracted),
        )

    @application.post(
        "/v1/outreach/generate-with-files",
        response_model=OutreachResponse,
    )
    async def generate_outreach_with_files(
        payload: Annotated[str, Form(description="JSON-encoded OutreachRequest")],
        files: Annotated[list[UploadFile], File(description="One to five reference files")],
        service: Annotated[OutreachService, Depends(get_service)],
    ) -> OutreachResponse:
        request_model = parse_multipart_payload(payload)
        extracted = await extract_uploads(files)
        combined_materials = [
            *request_model.reference_materials,
            *[
                ReferenceMaterial(
                    source_name=item.filename,
                    media_type=item.media_type,
                    content=item.content,
                )
                for item in extracted
            ],
        ]
        try:
            enriched_request = OutreachRequest.model_validate(
                {
                    **request_model.model_dump(mode="python"),
                    "reference_materials": combined_materials,
                }
            )
        except ValidationError as error:
            raise MaterialError(
                "reference_material_limit",
                "The combined direct and uploaded reference materials exceed the limits.",
                413,
            ) from error
        return await service.generate(enriched_request)

    if app_settings.app_enable_portal:

        @application.get("/portal", response_class=HTMLResponse, include_in_schema=False)
        async def sales_portal() -> HTMLResponse:
            html = DEMO_HTML_PATH.read_text(encoding="utf-8")
            runtime_config = (
                '<script>window.OUTREACH_API_BASE="/portal-api";</script>'
            )
            return HTMLResponse(html.replace("<head>", f"<head>{runtime_config}", 1))

        @application.get(
            "/portal-api/health",
            response_model=HealthResponse,
            include_in_schema=False,
        )
        async def portal_health() -> HealthResponse:
            return HealthResponse(status="ok")

        @application.get(
            "/portal-api/v1/research/status",
            response_model=ResearchStatusResponse,
            include_in_schema=False,
        )
        async def portal_research_status(
            client: Annotated[ResearchClient, Depends(get_research_client)],
        ) -> ResearchStatusResponse:
            return await research_status(client)

        @application.post(
            "/portal-api/v1/research/preview",
            response_model=ResearchPreviewResponse,
            include_in_schema=False,
        )
        async def portal_research_preview(
            payload: ResearchPreviewRequest,
            client: Annotated[ResearchClient, Depends(get_research_client)],
        ) -> ResearchPreviewResponse:
            return await preview_public_research(payload, client)

        @application.post(
            "/portal-api/v1/outreach/generate",
            response_model=OutreachResponse,
            include_in_schema=False,
        )
        async def portal_generate_outreach(
            payload: OutreachRequest,
            service: Annotated[OutreachService, Depends(get_service)],
        ) -> OutreachResponse:
            return await generate_outreach(payload, service)

        @application.post(
            "/portal-api/v1/outreach/generate-with-files",
            response_model=OutreachResponse,
            include_in_schema=False,
        )
        async def portal_generate_outreach_with_files(
            payload: Annotated[str, Form(description="JSON-encoded OutreachRequest")],
            files: Annotated[list[UploadFile], File(description="One to five reference files")],
            service: Annotated[OutreachService, Depends(get_service)],
        ) -> OutreachResponse:
            return await generate_outreach_with_files(payload, files, service)

    return application


def _requires_api_key(path: str, settings: Settings) -> bool:
    if settings.app_api_key is None:
        return False
    return path.startswith("/v1/") or path == "/metrics"


def _safe_route(request: Request) -> str:
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    if isinstance(route_path, str):
        return route_path
    known_static_paths = {
        "/health",
        "/ready",
        "/metrics",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/demo",
    }
    return request.url.path if request.url.path in known_static_paths else "unmatched"


app = create_app()
