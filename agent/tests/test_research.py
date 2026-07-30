"""Optional public-source research provider tests."""

import httpx
import pytest
import respx

from outreach_agent.research import ResearchError, TavilyResearchClient
from outreach_agent.schemas import ResearchPreviewRequest


@pytest.mark.asyncio
@respx.mock
async def test_tavily_research_marks_matching_company_domain_as_official() -> None:
    route = respx.post("https://api.tavily.com/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Harbor Therapeutics update",
                        "url": "https://harbor.example/news/update",
                        "content": "Harbor announced an early development program.",
                    },
                    {
                        "title": "Industry coverage",
                        "url": "https://news.example/harbor",
                        "content": "A third-party summary.",
                    },
                ]
            },
        )
    )
    client = TavilyResearchClient(api_key="secret", timeout_seconds=5, max_results=5)

    result = await client.preview(
        ResearchPreviewRequest(
            company_name="Harbor Therapeutics",
            website="https://harbor.example",
            query_context="early process development",
        )
    )

    assert route.called
    assert result.results[0].source_type == "official_website"
    assert result.results[0].confidence == "high"
    assert result.results[0].selected is True
    assert result.results[1].source_type == "public_web"
    assert result.results[1].selected is False


@pytest.mark.asyncio
@respx.mock
async def test_tavily_research_maps_timeout_to_safe_error() -> None:
    respx.post("https://api.tavily.com/search").mock(side_effect=httpx.ReadTimeout("slow"))
    client = TavilyResearchClient(api_key="secret", timeout_seconds=1, max_results=5)

    with pytest.raises(ResearchError, match="timed out") as captured:
        await client.preview(ResearchPreviewRequest(company_name="Harbor Therapeutics"))

    assert captured.value.code == "research_timeout"
    assert captured.value.status_code == 504
