"""Optional, source-traceable public-web research for target companies."""

from __future__ import annotations

from typing import Protocol
from urllib.parse import urlparse

import httpx
from pydantic import AnyHttpUrl

from outreach_agent.schemas import (
    ResearchPreviewRequest,
    ResearchPreviewResponse,
    ResearchResult,
    ResearchStatusResponse,
)


class ResearchError(Exception):
    """Safe error raised when public-source research cannot complete."""

    def __init__(self, code: str, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ResearchClient(Protocol):
    """Small provider-neutral interface used by the API."""

    def status(self) -> ResearchStatusResponse:
        """Describe whether research is available."""

    async def preview(self, request: ResearchPreviewRequest) -> ResearchPreviewResponse:
        """Return source-traceable public facts for human review."""


class DisabledResearchClient:
    """Fail-closed client used until an approved search provider is configured."""

    def status(self) -> ResearchStatusResponse:
        return ResearchStatusResponse(
            enabled=False,
            provider="disabled",
            supported_scopes=["target_company"],
            message="Public-web research is not configured for this environment.",
        )

    async def preview(self, request: ResearchPreviewRequest) -> ResearchPreviewResponse:
        del request
        raise ResearchError(
            "research_disabled",
            "Public-web research is not configured for this environment.",
            503,
        )


class TavilyResearchClient:
    """Tavily-backed public search with bounded results and no page crawling."""

    def __init__(
        self,
        *,
        api_key: str,
        timeout_seconds: float,
        max_results: int,
        endpoint: str = "https://api.tavily.com/search",
    ) -> None:
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._max_results = max_results
        self._endpoint = endpoint

    def status(self) -> ResearchStatusResponse:
        return ResearchStatusResponse(
            enabled=True,
            provider="tavily",
            supported_scopes=["target_company"],
            message="Public target-company research is available.",
        )

    async def preview(self, request: ResearchPreviewRequest) -> ResearchPreviewResponse:
        query = _build_query(request)
        requested_limit = min(request.max_results, self._max_results)
        try:
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                response = await client.post(
                    self._endpoint,
                    json={
                        "api_key": self._api_key,
                        "query": query,
                        "search_depth": "basic",
                        "max_results": requested_limit,
                        "include_answer": False,
                        "include_raw_content": False,
                    },
                )
                response.raise_for_status()
        except httpx.TimeoutException as error:
            raise ResearchError(
                "research_timeout",
                "Public-source research timed out. Please try again.",
                504,
            ) from error
        except httpx.HTTPError as error:
            raise ResearchError(
                "research_provider_error",
                "The public-source research provider request failed.",
            ) from error

        try:
            payload = response.json()
            raw_results = payload.get("results", [])
            results = [
                _normalize_result(item, request.website)
                for item in raw_results[:requested_limit]
                if isinstance(item, dict) and item.get("title") and item.get("url")
            ]
        except (TypeError, ValueError, AttributeError) as error:
            raise ResearchError(
                "invalid_research_response",
                "The public-source research provider returned an invalid response.",
            ) from error

        return ResearchPreviewResponse(
            status="completed",
            provider="tavily",
            query=query,
            results=results,
            warnings=[
                "Search snippets are untrusted context and must be reviewed before use.",
                "A result may refer to a similarly named company; verify identity and date.",
            ],
        )


def _build_query(request: ResearchPreviewRequest) -> str:
    parts = [f'"{request.company_name}"', "official company news pipeline partnership jobs"]
    if request.website is not None and request.website.host:
        parts.append(f"site:{request.website.host}")
    if request.query_context:
        parts.append(request.query_context)
    return " ".join(parts)


def _normalize_result(item: dict[str, object], website: object) -> ResearchResult:
    url = str(item["url"])
    snippet = str(item.get("content") or item.get("snippet") or "").strip()
    official_host = getattr(website, "host", None)
    result_host = (urlparse(url).hostname or "").lower()
    is_official = bool(
        official_host
        and (result_host == official_host or result_host.endswith(f".{official_host}"))
    )
    return ResearchResult(
        title=str(item["title"]).strip(),
        url=AnyHttpUrl(url),
        snippet=snippet[:2_000],
        source_type="official_website" if is_official else "public_web",
        confidence="high" if is_official else "needs_review",
        selected=is_official,
    )
