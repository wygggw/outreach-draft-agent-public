"""API contract tests using the local deterministic fake."""

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from outreach_agent.config import Settings
from outreach_agent.llm import (
    FakeLLM,
    FakeLLMMode,
    LLMOutput,
    LLMProviderError,
    LLMRequest,
)
from outreach_agent.main import create_app
from outreach_agent.schemas import (
    ResearchPreviewRequest,
    ResearchPreviewResponse,
    ResearchResult,
    ResearchStatusResponse,
)


class StaticLLM:
    """API-level test adapter that returns a selected provider result."""

    def __init__(self, output: LLMOutput) -> None:
        self.output = output

    async def generate(self, _request: LLMRequest) -> LLMOutput:
        return self.output


class ExplodingLLM:
    """Simulate an unexpected bug whose detail must not reach the caller."""

    async def generate(self, _request: LLMRequest) -> LLMOutput:
        raise ValueError("private-contact-detail")


class DiagnosticFailureLLM:
    """Return safe provider metadata while retaining a private raw error."""

    provider = "openai_compatible"
    model = "test-model"

    async def generate(self, _request: LLMRequest) -> LLMOutput:
        raise LLMProviderError(
            "private raw provider message",
            retry_count=2,
            diagnostics={
                "http_status": 503,
                "category": "server_error",
                "provider_error_type": "service_unavailable",
                "provider_error_code": "upstream_unavailable",
                "private_raw_field": "must-not-be-logged",
            },
        )


class StaticResearchClient:
    """Deterministic research provider used by API contract tests."""

    def status(self) -> ResearchStatusResponse:
        return ResearchStatusResponse(
            enabled=True,
            provider="static",
            supported_scopes=["target_company"],
            message="Research is available.",
        )

    async def preview(self, request: ResearchPreviewRequest) -> ResearchPreviewResponse:
        return ResearchPreviewResponse(
            status="completed",
            provider="static",
            query=request.company_name,
            results=[
                ResearchResult(
                    title="Target Therapeutics official update",
                    url="https://target.example/news/update",
                    snippet="The company announced an early development program.",
                    source_type="official_website",
                    confidence="high",
                    selected=True,
                )
            ],
            warnings=["Review before use."],
        )


def valid_output(*, channel: str = "linkedin") -> LLMOutput:
    return LLMOutput(
        subject="Valid subject" if channel == "email" else None,
        body="Valid body",
        angle="Valid angle",
        rationale="Valid rationale",
        cta="Valid CTA",
        provider="static",
        model="static-model",
    )


@pytest.fixture
def payload() -> dict[str, Any]:
    return {
        "channel": "linkedin",
        "stage": "first_touch",
        "language": "English",
        "sender": {
            "name": "Jordan Lee",
            "title": "Business Development Manager",
        },
        "sender_company": {
            "name": "Example Bio Services",
            "description": "A fictional development services company.",
        },
        "product": {
            "name": "Early process development",
            "description": "A fictional service used only for tests.",
            "proof_points": ["Documented quality process"],
        },
        "target_company": {
            "name": "Target Therapeutics",
            "description": "A fictional biotechnology company.",
            "region": "United Kingdom",
        },
        "contact": {
            "name": "Alex Morgan",
            "title": "R&D Director",
            "current_company": "Target Therapeutics",
        },
        "user_instruction": "Keep the tone calm and exploratory.",
    }


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(FakeLLM())) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_generate_echoes_published_strategy_and_config_version(
    client: TestClient,
    payload: dict[str, Any],
) -> None:
    payload["integration_context"] = {
        "workspace_id": "ws_001",
        "sender_profile_id": "sender_001",
        "company_id": "company_001",
        "contact_id": "contact_001",
        "strategy_id": "conservative_icebreaker",
        "agent_config_version_id": "cfg_2026_08_02_v1",
        "agent_config": {
            "tone_profile": "calm_professional",
            "length_preference": "compact",
            "cta_preference": "relevance_question",
        },
        "material_ids": [],
    }

    response = client.post("/v1/outreach/generate", json=payload)

    assert response.status_code == 200
    generation = response.json()["generation"]
    assert generation["strategy_id"] == "conservative_icebreaker"
    assert generation["agent_config_version_id"] == "cfg_2026_08_02_v1"


def test_sales_portal_is_disabled_by_default(client: TestClient) -> None:
    assert client.get("/portal").status_code == 404


def test_research_is_disabled_by_default(client: TestClient) -> None:
    status_response = client.get("/v1/research/status")
    preview_response = client.post(
        "/v1/research/preview",
        json={"company_name": "Target Therapeutics"},
    )

    assert status_response.status_code == 200
    assert status_response.json()["enabled"] is False
    assert preview_response.status_code == 503


def test_research_preview_returns_traceable_sources() -> None:
    app = create_app(FakeLLM(), research_client=StaticResearchClient())
    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/research/preview",
            json={
                "company_name": "Target Therapeutics",
                "website": "https://target.example",
            },
        )

    assert response.status_code == 200
    result = response.json()
    assert result["provider"] == "static"
    assert result["results"][0]["source_type"] == "official_website"
    assert result["results"][0]["selected"] is True


def test_generate_linkedin_has_no_subject(client: TestClient, payload: dict[str, Any]) -> None:
    response = client.post("/v1/outreach/generate", json=payload)

    assert response.status_code == 200
    result = response.json()
    assert result["channel"] == "linkedin"
    assert result["draft"]["subject"] is None
    assert "Alex Morgan" in result["draft"]["body"]
    assert result["generation"]["provider"] == "fake"
    assert result["generation"]["model"] == "fake-model"
    assert result["generation"]["prompt_version"] == "stage-c-v0.2"
    assert result["generation"]["retry_count"] == 0
    assert result["generation"]["duration_ms"] >= 0
    assert result["generation"]["request_id"] == response.headers["X-Request-ID"]
    assert result["draft"]["suppressed"] is False
    assert result["send_readiness"]["status"] == "ready_for_review"
    assert result["analysis"] == {
        "contact_role": "r_and_d_scientific",
        "match_status": "supported_candidate",
        "cta_level": "relevance_check",
        "commitment_level": "no_interaction",
        "evidence_signals": [
            {
                "fact": "A fictional biotechnology company.",
                "source_field": "target_company.description",
            },
            {"fact": "R&D Director", "source_field": "contact.title"},
            {
                "fact": "Documented quality process",
                "source_field": "product.proof_points[0]",
            },
        ],
    }
    assert result["facts_used"][0] == {
        "fact": "Example Bio Services",
        "source_field": "sender_company.name",
    }


def test_production_api_uses_the_reviewed_r35_prompt(
    payload: dict[str, Any],
) -> None:
    api_key = "production-test-key-value"
    settings = Settings(
        app_env="production",
        app_api_key=api_key,
        app_enable_demo=False,
        app_enable_docs=False,
        outreach_prompt_variant="r35",
        llm_provider="openai_compatible",
        llm_base_url="https://provider.example/v1",
    )

    with TestClient(create_app(FakeLLM(), settings)) as test_client:
        response = test_client.post(
            "/v1/outreach/generate",
            json=payload,
            headers={"X-API-Key": api_key},
        )

    assert response.status_code == 200
    assert (
        response.json()["generation"]["prompt_version"]
        == "stage-c-r3.5-v0.16"
    )


def test_local_sales_portal_uses_r35_without_exposing_the_api_key(
    payload: dict[str, Any],
) -> None:
    api_key = "production-test-key-value"
    settings = Settings(
        app_env="production",
        app_api_key=api_key,
        app_enable_demo=False,
        app_enable_docs=False,
        app_enable_portal=True,
        outreach_prompt_variant="r35",
        llm_provider="openai_compatible",
        llm_base_url="https://provider.example/v1",
    )

    with TestClient(create_app(FakeLLM(), settings)) as test_client:
        page = test_client.get("/portal")
        portal_response = test_client.post(
            "/portal-api/v1/outreach/generate",
            json=payload,
        )
        protected_response = test_client.post("/v1/outreach/generate", json=payload)

    assert page.status_code == 200
    assert 'window.OUTREACH_API_BASE="/portal-api"' in page.text
    assert api_key not in page.text
    assert '<select id="language">' in page.text
    assert 'value="German"' in page.text
    assert 'value="Portuguese"' in page.text
    assert 'value="Japanese"' not in page.text
    assert 'value="custom">其他语言（自定义）' not in page.text
    assert portal_response.status_code == 200
    assert (
        portal_response.json()["generation"]["prompt_version"]
        == "stage-c-r3.5-v0.16"
    )
    assert protected_response.status_code == 401


def test_preflight_exposes_gaps_and_choices_without_calling_the_model(
    payload: dict[str, Any],
) -> None:
    gap_payload = deepcopy(payload)
    gap_payload["contact"] = {
        "linkedin_url": "https://www.linkedin.com/in/example-contact",
    }
    app = create_app(ExplodingLLM())

    with TestClient(app) as test_client:
        response = test_client.post("/v1/outreach/preflight", json=gap_payload)

    assert response.status_code == 200
    result = response.json()
    assert result["send_readiness"]["status"] == "needs_more_information"
    assert result["requires_user_choice"] is True
    assert result["analysis"]["contact_role"] == "unknown"
    assert result["analysis"]["cta_level"] == "scope_check"
    assert result["analysis"]["commitment_level"] == "no_interaction"
    assert result["missing_information"]
    options = {item["action"]: item for item in result["options"]}
    assert options["add_information"]["recommended"] is True
    assert options["verify_contact"]["recommended"] is True
    assert options["preview_target_company_research"]["available"] is True
    assert options["continue_cautiously"]["available"] is True


def test_generate_email_has_subject(client: TestClient, payload: dict[str, Any]) -> None:
    email_payload = deepcopy(payload)
    email_payload["channel"] = "email"
    email_payload["stage"] = "follow_up"

    response = client.post("/v1/outreach/generate", json=email_payload)

    assert response.status_code == 200
    result = response.json()
    assert result["channel"] == "email"
    assert result["stage"] == "follow_up"
    assert result["draft"]["subject"] == ("Early process development and Target Therapeutics")


@pytest.mark.parametrize("channel", ["wechat", "", None])
def test_rejects_unsupported_channel(
    client: TestClient, payload: dict[str, Any], channel: object
) -> None:
    invalid_payload = deepcopy(payload)
    invalid_payload["channel"] = channel

    response = client.post("/v1/outreach/generate", json=invalid_payload)

    assert response.status_code == 422


def test_contact_requires_linkedin_url_or_role_context(
    client: TestClient, payload: dict[str, Any]
) -> None:
    invalid_payload = deepcopy(payload)
    invalid_payload["contact"] = {"name": "Alex Morgan"}

    response = client.post("/v1/outreach/generate", json=invalid_payload)

    assert response.status_code == 422
    assert "provide linkedin_url" in response.text


def test_linkedin_url_is_sufficient_contact_input(
    client: TestClient, payload: dict[str, Any]
) -> None:
    url_only_payload = deepcopy(payload)
    url_only_payload["contact"] = {"linkedin_url": "https://www.linkedin.com/in/example-profile"}

    response = client.post("/v1/outreach/generate", json=url_only_payload)

    assert response.status_code == 200
    assert response.json()["missing_information"] == [
        "contact role or known responsibility",
        "contact name",
    ]


def test_rejects_overlong_known_responsibility(client: TestClient, payload: dict[str, Any]) -> None:
    invalid_payload = deepcopy(payload)
    invalid_payload["contact"] = {
        "department": "Research",
        "seniority": "Director",
        "known_responsibilities": ["x" * 1_001],
    }

    response = client.post("/v1/outreach/generate", json=invalid_payload)

    assert response.status_code == 422
    assert "at most 1000 characters" in response.text


@pytest.mark.parametrize(
    ("mode", "status_code", "error_code"),
    [
        (FakeLLMMode.FAILURE, 502, "llm_failure"),
        (FakeLLMMode.TIMEOUT, 504, "llm_timeout"),
    ],
)
def test_maps_fake_provider_errors(
    payload: dict[str, Any],
    mode: FakeLLMMode,
    status_code: int,
    error_code: str,
) -> None:
    with TestClient(create_app(FakeLLM(mode=mode))) as test_client:
        response = test_client.post("/v1/outreach/generate", json=payload)

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == error_code


def test_provider_failure_logs_only_safe_diagnostics(
    payload: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with TestClient(create_app(DiagnosticFailureLLM())) as test_client:
        response = test_client.post(
            "/v1/outreach/generate",
            json=payload,
            headers={"X-Request-ID": "provider-diagnostic-test"},
        )

    captured = capsys.readouterr().err
    assert response.status_code == 502
    assert '"event":"llm_provider_failure"' in captured
    assert '"request_id":"provider-diagnostic-test"' in captured
    assert '"retry_count":2' in captured
    assert '"provider_http_status":503' in captured
    assert '"provider_category":"server_error"' in captured
    assert "private raw provider message" not in captured
    assert "must-not-be-logged" not in captured


@pytest.mark.parametrize(
    ("channel", "output"),
    [
        ("linkedin", replace(valid_output(), angle="")),
        ("linkedin", replace(valid_output(), body="x" * 20_001)),
        ("email", replace(valid_output(channel="email"), subject="x" * 301)),
        ("email", replace(valid_output(channel="email"), subject=None)),
        ("linkedin", replace(valid_output(), subject="Unexpected subject")),
        ("linkedin", replace(valid_output(), body="")),
        ("linkedin", replace(valid_output(), warnings=("x" * 2_001,))),
        ("linkedin", replace(valid_output(), warnings=tuple("warning" for _ in range(101)))),
    ],
    ids=[
        "empty-angle",
        "overlong-body",
        "overlong-email-subject",
        "email-without-subject",
        "linkedin-with-subject",
        "empty-body",
        "overlong-list-item",
        "too-many-list-items",
    ],
)
def test_maps_invalid_provider_output_to_502(
    payload: dict[str, Any],
    channel: str,
    output: LLMOutput,
) -> None:
    invalid_payload = deepcopy(payload)
    invalid_payload["channel"] = channel

    with TestClient(create_app(StaticLLM(output))) as test_client:
        response = test_client.post(
            "/v1/outreach/generate",
            json=invalid_payload,
            headers={"X-Request-ID": "invalid-output-test"},
        )

    assert response.status_code == 502
    assert response.json() == {
        "error": {
            "code": "invalid_llm_output",
            "message": "The language model returned an unusable result.",
            "request_id": "invalid-output-test",
        }
    }


def test_validation_error_uses_safe_unified_envelope(
    client: TestClient,
    payload: dict[str, Any],
) -> None:
    invalid_payload = deepcopy(payload)
    invalid_payload["channel"] = "private-invalid-value"

    response = client.post(
        "/v1/outreach/generate",
        json=invalid_payload,
        headers={"X-Request-ID": "validation-test"},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["request_id"] == "validation-test"
    assert "private-invalid-value" not in response.text


def test_api_key_protects_v1_and_metrics(payload: dict[str, Any]) -> None:
    settings = Settings(app_api_key="test-api-key-value")
    with TestClient(create_app(FakeLLM(), settings)) as test_client:
        unauthorized = test_client.post("/v1/outreach/generate", json=payload)
        authorized = test_client.post(
            "/v1/outreach/generate",
            json=payload,
            headers={"X-API-Key": "test-api-key-value"},
        )
        metrics = test_client.get(
            "/metrics",
            headers={"X-API-Key": "test-api-key-value"},
        )

    assert unauthorized.status_code == 401
    assert authorized.status_code == 200
    assert metrics.status_code == 200
    assert "outreach_http_requests_total" in metrics.text
    assert "outreach_llm_requests_total" in metrics.text
    assert "Alex Morgan" not in metrics.text
    assert "Example Bio Services" not in metrics.text


def test_rejects_oversized_request_before_validation() -> None:
    settings = Settings(app_max_request_bytes=1_024)
    with TestClient(create_app(FakeLLM(), settings)) as test_client:
        response = test_client.post(
            "/v1/outreach/generate",
            content=b"x" * 1_025,
            headers={
                "Content-Type": "application/json",
                "X-Request-ID": "large-request-test",
            },
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert response.headers["X-Request-ID"] == "large-request-test"


def test_replaces_unsafe_request_id(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "bad\nrequest-id"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "bad\nrequest-id"
    assert len(response.headers["X-Request-ID"]) == 32


def test_unexpected_error_is_redacted(payload: dict[str, Any]) -> None:
    with TestClient(create_app(ExplodingLLM())) as test_client:
        response = test_client.post(
            "/v1/outreach/generate",
            json=payload,
            headers={"X-Request-ID": "unexpected-error-test"},
        )

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "private-contact-detail" not in response.text
