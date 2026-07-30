"""Tests for the provider-neutral OpenAI-compatible HTTP adapter."""

import asyncio
import json
from typing import Any

import httpx
import pytest

from outreach_agent.config import Settings
from outreach_agent.llm import (
    InvalidLLMOutputError,
    LLMProviderError,
    LLMRequest,
    LLMTimeoutError,
)
from outreach_agent.main import build_default_client
from outreach_agent.openai_compatible import (
    OUTPUT_TOKEN_LIMIT_NOT_ENFORCED_WARNING,
    OpenAICompatibleLLM,
)


def request() -> LLMRequest:
    return LLMRequest(
        system_prompt="System boundaries.",
        user_prompt="Generate a draft as JSON.",
        response_schema={"type": "object"},
    )


def compatible_envelope() -> dict[str, Any]:
    content = {
        "channel": "linkedin",
        "language": "English",
        "draft": {
            "subject": None,
            "body": "Hello",
            "suppressed": False,
        },
        "send_readiness": {
            "status": "ready_for_review",
            "recommendation": "Complete human review.",
            "reasons": ["Supplied context supports a reviewable draft."],
            "required_actions": ["Review before sending."],
        },
        "strategy": {
            "angle": "Relevant angle",
            "value_sentence": "A supported value sentence.",
            "rationale": "Short rationale",
            "cta": "Open to comparing notes?",
        },
        "facts_used": [
            {"fact": "Sender", "source_field": "sender_company.name"},
        ],
        "assumptions": [],
        "missing_information": ["contact name"],
        "conflicts": [],
        "warnings": [],
    }
    return {
        "choices": [{"message": {"content": json.dumps(content)}}],
        "usage": {"prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168},
    }


def responses_stream(content: dict[str, Any] | None = None) -> str:
    output_text = json.dumps(
        content or json.loads(compatible_envelope()["choices"][0]["message"]["content"])
    )
    events = [
        {"type": "response.created", "response": {"status": "in_progress"}},
        {"type": "response.output_text.delta", "delta": output_text[:20]},
        {"type": "response.output_text.delta", "delta": output_text[20:]},
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": output_text,
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "usage": {"input_tokens": 234, "output_tokens": 67},
            },
        },
    ]
    return "\n\n".join(
        [*(f"data: {json.dumps(event)}" for event in events), "data: [DONE]"]
    )


@pytest.mark.asyncio
async def test_calls_chat_completions_and_parses_output() -> None:
    captured: dict[str, object] = {}

    async def handler(http_request: httpx.Request) -> httpx.Response:
        captured["url"] = str(http_request.url)
        captured["authorization"] = http_request.headers.get("Authorization")
        captured["body"] = json.loads(http_request.content)
        return httpx.Response(200, json=compatible_envelope())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="example-model",
            api_key="secret-value",
            client=client,
        )
        output = await adapter.generate(request())

    assert captured["url"] == "https://provider.example/v1/chat/completions"
    assert captured["authorization"] == "Bearer secret-value"
    assert isinstance(captured["body"], dict)
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert output.body == "Hello"
    assert output.suppressed is False
    assert output.send_readiness == "ready_for_review"
    assert output.value_sentence == "A supported value sentence."
    assert output.facts_used[0].source_field == "sender_company.name"
    assert output.provider == "openai_compatible"
    assert output.model == "example-model"
    assert output.input_tokens == 123
    assert output.output_tokens == 45


@pytest.mark.asyncio
async def test_calls_streaming_responses_endpoint_and_parses_output() -> None:
    captured: dict[str, object] = {}

    async def handler(http_request: httpx.Request) -> httpx.Response:
        captured["url"] = str(http_request.url)
        captured["authorization"] = http_request.headers.get("Authorization")
        captured["accept"] = http_request.headers.get("Accept")
        captured["body"] = json.loads(http_request.content)
        return httpx.Response(
            200,
            text=responses_stream(),
            headers={"Content-Type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1/chat/completions",
            model="responses-model",
            api_key="secret-value",
            api_mode="responses_stream",
            json_schema_mode=True,
            max_output_tokens=800,
            reasoning_effort="medium",
            store=False,
            client=client,
        )
        output = await adapter.generate(request())

    assert captured["url"] == "https://provider.example/v1/responses"
    assert captured["authorization"] == "Bearer secret-value"
    assert captured["accept"] == "text/event-stream"
    assert isinstance(captured["body"], dict)
    body = captured["body"]
    assert body["stream"] is True
    assert body["input"][0]["role"] == "system"
    assert body["input"][0]["content"][0]["type"] == "input_text"
    assert body["text"]["format"] == {
        "type": "json_schema",
        "name": "outreach_response",
        "strict": True,
        "schema": {"type": "object"},
    }
    assert body["reasoning"] == {"effort": "medium"}
    assert body["max_output_tokens"] == 800
    assert body["store"] is False
    assert output.body == "Hello"
    assert output.retry_count == 0
    assert output.input_tokens == 234
    assert output.output_tokens == 67


@pytest.mark.asyncio
async def test_retries_provider_error_embedded_in_responses_stream() -> None:
    attempts = 0
    failure_events = [
        {
            "type": "error",
            "error": {
                "type": "service_unavailable_error",
                "code": "server_is_overloaded",
                "message": "Private provider detail.",
            },
        },
        {
            "type": "response.failed",
            "response": {
                "error": {
                    "code": "server_is_overloaded",
                    "message": "Private provider detail.",
                }
            },
        },
    ]
    failure_stream = "\n\n".join(
        f"data: {json.dumps(event)}" for event in failure_events
    )

    async def handler(_http_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                200,
                text=failure_stream,
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            text=responses_stream(),
            headers={"Content-Type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="responses-model",
            api_mode="responses_stream",
            max_retries=1,
            retry_backoff_base_seconds=0,
            client=client,
        )
        output = await adapter.generate(request())

    assert attempts == 2
    assert output.retry_count == 1


@pytest.mark.asyncio
async def test_allows_local_provider_without_api_key_or_json_mode() -> None:
    async def handler(http_request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in http_request.headers
        body = json.loads(http_request.content)
        assert "response_format" not in body
        return httpx.Response(200, json=compatible_envelope())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="http://127.0.0.1:11434/v1/chat/completions",
            model="local-model",
            json_mode=False,
            client=client,
        )
        output = await adapter.generate(request())

    assert output.model == "local-model"


@pytest.mark.asyncio
async def test_can_send_strict_json_schema_temperature_and_reasoning_effort() -> None:
    captured: dict[str, object] = {}

    async def handler(http_request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(http_request.content)
        return httpx.Response(200, json=compatible_envelope())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="http://127.0.0.1:11434/v1",
            model="local-model",
            json_schema_mode=True,
            temperature=0,
            store=False,
            reasoning_effort="medium",
            client=client,
        )
        await adapter.generate(request())

    assert isinstance(captured["body"], dict)
    assert captured["body"]["temperature"] == 0
    assert captured["body"]["store"] is False
    assert captured["body"]["reasoning_effort"] == "medium"
    assert captured["body"]["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "outreach_response",
            "strict": True,
            "schema": {"type": "object"},
        },
    }


@pytest.mark.asyncio
async def test_can_avoid_duplicate_schema_text_and_bound_output_tokens() -> None:
    captured: dict[str, object] = {}

    async def handler(http_request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(http_request.content)
        return httpx.Response(200, json=compatible_envelope())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="http://127.0.0.1:11434/v1",
            model="local-model",
            json_schema_mode=True,
            embed_schema_in_prompt=False,
            max_output_tokens=800,
            client=client,
        )
        await adapter.generate(request())

    assert isinstance(captured["body"], dict)
    assert captured["body"]["messages"][0]["content"] == "System boundaries."
    assert captured["body"]["max_tokens"] == 800
    assert captured["body"]["response_format"]["json_schema"]["schema"] == {
        "type": "object"
    }


@pytest.mark.asyncio
async def test_compact_r33_response_uses_request_token_cap_and_defaults() -> None:
    captured: dict[str, object] = {}
    compact_content = {
        "draft": {
            "subject": None,
            "body": "Hello from Sender. Would Service be useful?",
            "suppressed": False,
        },
        "cta": "Would Service be useful?",
        "facts_used": [
            {"fact": "Service", "source_field": "product.name"},
        ],
    }

    async def handler(http_request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(http_request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(compact_content)}}
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 80},
            },
        )

    compact_request = LLMRequest(
        system_prompt="System boundaries.",
        user_prompt="Generate compact R3.3 JSON.",
        response_schema={"type": "object"},
        metadata={
            "compact_response": "true",
            "request_max_output_tokens": "650",
        },
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="http://127.0.0.1:11434/v1",
            model="local-model",
            max_output_tokens=800,
            client=client,
        )
        output = await adapter.generate(compact_request)

    assert isinstance(captured["body"], dict)
    assert captured["body"]["max_tokens"] == 650
    assert output.body == compact_content["draft"]["body"]
    assert output.cta == compact_content["cta"]
    assert output.angle == ""
    assert output.facts_used[0].source_field == "product.name"


@pytest.mark.asyncio
async def test_reasoning_model_uses_completion_token_cap() -> None:
    captured: dict[str, object] = {}

    async def handler(http_request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(http_request.content)
        return httpx.Response(200, json=compatible_envelope())

    capped_request = LLMRequest(
        system_prompt="System boundaries.",
        user_prompt="Generate compact JSON.",
        response_schema={"type": "object"},
        metadata={"request_max_output_tokens": "650"},
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="reasoning-model",
            max_output_tokens=800,
            reasoning_effort="low",
            client=client,
        )
        await adapter.generate(capped_request)

    assert isinstance(captured["body"], dict)
    assert captured["body"]["max_completion_tokens"] == 650
    assert "max_tokens" not in captured["body"]
    assert captured["body"]["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_warns_when_gateway_reports_more_tokens_than_requested() -> None:
    async def handler(_http_request: httpx.Request) -> httpx.Response:
        envelope = compatible_envelope()
        envelope["usage"] = {
            "prompt_tokens": 100,
            "completion_tokens": 901,
        }
        return httpx.Response(200, json=envelope)

    capped_request = LLMRequest(
        system_prompt="System boundaries.",
        user_prompt="Generate compact JSON.",
        response_schema={"type": "object"},
        metadata={"request_max_output_tokens": "650"},
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="reasoning-model",
            reasoning_effort="none",
            client=client,
        )
        output = await adapter.generate(capped_request)

    assert output.output_tokens == 901
    assert OUTPUT_TOKEN_LIMIT_NOT_ENFORCED_WARNING in output.warnings


@pytest.mark.asyncio
async def test_keeps_schema_text_when_strict_schema_transport_is_unavailable() -> None:
    captured: dict[str, object] = {}

    async def handler(http_request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(http_request.content)
        return httpx.Response(200, json=compatible_envelope())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="http://127.0.0.1:11434/v1",
            model="local-model",
            json_mode=False,
            embed_schema_in_prompt=False,
            client=client,
        )
        await adapter.generate(request())

    assert isinstance(captured["body"], dict)
    assert '"type": "object"' in captured["body"]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_retries_temporary_provider_failure() -> None:
    attempts = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503)
        return httpx.Response(200, json=compatible_envelope())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="example-model",
            max_retries=1,
            retry_backoff_base_seconds=0,
            client=client,
        )
        output = await adapter.generate(request())

    assert attempts == 2
    assert output.retry_count == 1


@pytest.mark.asyncio
async def test_classifies_rate_limit_without_exposing_raw_error_message() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={
                "Retry-After": "120",
                "x-ratelimit-remaining-tokens": "0",
            },
            json={
                "error": {
                    "type": "rate_limit_error",
                    "code": "tokens_exceeded",
                    "message": "secret account and request detail",
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="example-model",
            max_retries=0,
            client=client,
        )
        with pytest.raises(LLMProviderError) as raised:
            await adapter.generate(request())

    error = raised.value
    assert "secret account" not in str(error)
    assert error.diagnostics == {
        "http_status": 429,
        "category": "token_rate_limited",
        "provider_error_type": "rate_limit_error",
        "provider_error_code": "tokens_exceeded",
        "retry_after_seconds": 120.0,
        "rate_limit_headers": {
            "retry-after": "120",
            "x-ratelimit-remaining-tokens": "0",
        },
    }


@pytest.mark.asyncio
async def test_classifies_quota_exhaustion_without_raw_provider_text() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={
                "error": {
                    "type": "insufficient_quota",
                    "code": "billing_hard_limit",
                    "message": "private billing detail",
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="example-model",
            max_retries=0,
            client=client,
        )
        with pytest.raises(LLMProviderError) as raised:
            await adapter.generate(request())

    assert "private billing detail" not in str(raised.value)
    assert raised.value.diagnostics["category"] == "quota_exhausted"


@pytest.mark.asyncio
async def test_extracts_safe_rate_scope_and_retry_hint_without_raw_text() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={
                "error": {
                    "type": "rate_limit_error",
                    "code": "rate_limit_exceeded",
                    "message": (
                        "Requests per day limit reached for a private account. "
                        "Please try again in 12.5 minutes. Secret detail follows."
                    ),
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="example-model",
            max_retries=0,
            client=client,
        )
        with pytest.raises(LLMProviderError) as raised:
            await adapter.generate(request())

    diagnostics = raised.value.diagnostics
    assert diagnostics["rate_limit_scope"] == "requests_per_day"
    assert diagnostics["retry_after_hint_seconds"] == 750.0
    assert "private account" not in json.dumps(diagnostics)
    assert "Secret detail" not in str(raised.value)


@pytest.mark.asyncio
async def test_maps_timeout_without_exposing_request_details() -> None:
    async def handler(http_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("secret provider detail", request=http_request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="example-model",
            max_retries=0,
            client=client,
        )
        with pytest.raises(LLMTimeoutError, match="request timed out"):
            await adapter.generate(request())


@pytest.mark.asyncio
async def test_total_deadline_cancels_slow_provider() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.05)
        return httpx.Response(200, json=compatible_envelope())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="example-model",
            timeout_seconds=0.01,
            max_retries=0,
            client=client,
        )
        with pytest.raises(LLMTimeoutError):
            await adapter.generate(request())


@pytest.mark.asyncio
async def test_rejects_invalid_model_json() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not-json"}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="example-model",
            client=client,
        )
        with pytest.raises(InvalidLLMOutputError, match="not valid JSON"):
            await adapter.generate(request())


@pytest.mark.asyncio
async def test_does_not_retry_non_retryable_client_error() -> None:
    attempts = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleLLM(
            base_url="https://provider.example/v1",
            model="example-model",
            max_retries=2,
            client=client,
        )
        with pytest.raises(LLMProviderError, match="HTTP 401"):
            await adapter.generate(request())

    assert attempts == 1


def test_default_client_can_be_configured_without_api_key() -> None:
    client = build_default_client(
        Settings(
            llm_provider="openai_compatible",
            llm_model="local-model",
            llm_base_url="http://127.0.0.1:11434/v1",
            llm_api_key=None,
        )
    )

    assert isinstance(client, OpenAICompatibleLLM)
    assert client.api_key is None


def test_default_client_receives_prompt_transport_limits() -> None:
    client = build_default_client(
        Settings(
            llm_provider="openai_compatible",
            llm_model="local-model",
            llm_base_url="http://127.0.0.1:11434/v1",
            llm_json_schema_mode=True,
            llm_embed_schema_in_prompt=False,
            llm_max_output_tokens=800,
            llm_store=False,
            llm_reasoning_effort="medium",
            llm_api_mode="responses_stream",
        )
    )

    assert isinstance(client, OpenAICompatibleLLM)
    assert client.embed_schema_in_prompt is False
    assert client.max_output_tokens == 800
    assert client.store is False
    assert client.reasoning_effort == "medium"
    assert client.api_mode == "responses_stream"
    assert client.endpoint == "http://127.0.0.1:11434/v1/responses"


def test_compatible_provider_requires_base_url() -> None:
    with pytest.raises(RuntimeError, match="LLM_BASE_URL is required"):
        build_default_client(
            Settings(
                llm_provider="openai_compatible",
                llm_model="example-model",
                llm_base_url=None,
            )
        )
