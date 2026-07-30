"""Run a local sales portal that proxies browser requests to the secured Agent API."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

PORTAL_HTML_PATH = (
    Path(__file__).resolve().parents[1] / "outreach_agent" / "static" / "demo.html"
)
ALLOWED_UPSTREAM_REQUESTS = {
    ("GET", "/health"),
    ("GET", "/ready"),
    ("GET", "/v1/research/status"),
    ("POST", "/v1/research/preview"),
    ("POST", "/v1/outreach/preflight"),
    ("POST", "/v1/outreach/generate"),
    ("POST", "/v1/outreach/generate-with-files"),
    ("POST", "/v1/materials/extract"),
}


def create_sales_portal(
    *,
    api_base_url: str,
    api_key: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create a same-origin browser portal without exposing the upstream API key."""

    if not api_key:
        raise ValueError("OUTREACH_API_KEY is required.")
    normalized_base_url = api_base_url.rstrip("/")

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.upstream_client = httpx.AsyncClient(
            base_url=normalized_base_url,
            timeout=httpx.Timeout(230.0),
            transport=transport,
        )
        try:
            yield
        finally:
            await application.state.upstream_client.aclose()

    application = FastAPI(
        title="BridgeX Sales Portal",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @application.get("/", response_class=HTMLResponse)
    async def portal() -> HTMLResponse:
        html = PORTAL_HTML_PATH.read_text(encoding="utf-8")
        runtime_config = (
            '<script>window.OUTREACH_API_BASE="/agent-api";</script>'
        )
        return HTMLResponse(html.replace("<head>", f"<head>{runtime_config}", 1))

    @application.get("/portal-health")
    async def portal_health() -> dict[str, str]:
        return {"status": "ok"}

    @application.api_route(
        "/agent-api/{path:path}",
        methods=["GET", "POST"],
    )
    async def proxy_agent_api(path: str, request: Request) -> Response:
        upstream_path = f"/{path}"
        if (request.method, upstream_path) not in ALLOWED_UPSTREAM_REQUESTS:
            return JSONResponse(
                status_code=404,
                content={"error": {"code": "portal_route_not_found"}},
            )

        headers = {"X-API-Key": api_key}
        content_type = request.headers.get("content-type")
        if content_type:
            headers["Content-Type"] = content_type
        request_id = request.headers.get("x-request-id")
        if request_id:
            headers["X-Request-ID"] = request_id

        client: httpx.AsyncClient = request.app.state.upstream_client
        try:
            upstream = await client.request(
                request.method,
                upstream_path,
                content=await request.body(),
                headers=headers,
            )
        except httpx.HTTPError:
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "code": "agent_api_unavailable",
                        "message": "Agent API 暂时不可用，请稍后重试。",
                    }
                },
            )

        response_headers = {}
        if upstream.headers.get("content-type"):
            response_headers["Content-Type"] = upstream.headers["content-type"]
        if upstream.headers.get("x-request-id"):
            response_headers["X-Request-ID"] = upstream.headers["x-request-id"]
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=response_headers,
        )

    return application


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4173)
    return parser.parse_args()


def resolve_api_key() -> str:
    """Load the portal's upstream key without printing or embedding it in the page."""

    api_key = os.environ.get("OUTREACH_API_KEY", "")
    if api_key:
        return api_key

    container_name = os.environ.get("OUTREACH_DOCKER_CONTAINER", "")
    if not container_name:
        return ""
    completed = subprocess.run(
        ["docker", "inspect", container_name],
        check=True,
        capture_output=True,
        text=True,
    )
    inspection = json.loads(completed.stdout)
    environment = inspection[0]["Config"]["Env"]
    key_line = next(
        (item for item in environment if item.startswith("APP_API_KEY=")),
        "",
    )
    return key_line.removeprefix("APP_API_KEY=")


def main() -> None:
    args = parse_args()
    api_key = resolve_api_key()
    api_base_url = os.environ.get(
        "OUTREACH_API_BASE_URL",
        "http://127.0.0.1:8000",
    )
    application = create_sales_portal(
        api_base_url=api_base_url,
        api_key=api_key,
    )
    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
