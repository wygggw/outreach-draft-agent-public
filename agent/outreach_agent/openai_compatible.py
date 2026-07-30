"""Generic adapter for OpenAI-compatible Chat Completions and Responses APIs."""

import asyncio
import json
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import monotonic
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import httpx

from outreach_agent.llm import (
    InvalidLLMOutputError,
    LLMFact,
    LLMOutput,
    LLMProviderError,
    LLMRequest,
    LLMTimeoutError,
)

OUTPUT_TOKEN_LIMIT_NOT_ENFORCED_WARNING = (
    "The provider reported completion tokens above the requested output limit; "
    "the upstream gateway may not enforce max_completion_tokens."
)


class OpenAICompatibleLLM:
    """Call a configurable OpenAI-compatible text-generation endpoint.

    The adapter intentionally uses plain HTTP rather than a provider SDK so the
    service is not tied to one vendor. Hosted services commonly require an API
    key; local compatible servers may leave it unset. Both synchronous Chat
    Completions and streaming Responses transports are supported.
    """

    provider = "openai_compatible"
    _SAFE_RATE_LIMIT_HEADERS = (
        "retry-after",
        "x-ratelimit-limit-requests",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-reset-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-tokens",
    )

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        api_mode: Literal["chat_completions", "responses_stream"] = "chat_completions",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_backoff_base_seconds: float = 0.5,
        retry_backoff_max_seconds: float = 8.0,
        json_mode: bool = True,
        json_schema_mode: bool = False,
        embed_schema_in_prompt: bool = True,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        store: bool | None = None,
        reasoning_effort: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_mode = api_mode
        self.endpoint = self._build_endpoint(base_url, api_mode)
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_base_seconds = retry_backoff_base_seconds
        self.retry_backoff_max_seconds = retry_backoff_max_seconds
        self.json_mode = json_mode
        self.json_schema_mode = json_schema_mode
        self.embed_schema_in_prompt = embed_schema_in_prompt
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.store = store
        self.reasoning_effort = reasoning_effort
        self._client = client

    async def generate(self, request: LLMRequest) -> LLMOutput:
        """Generate one draft and normalize the provider's JSON response."""

        schema_json = json.dumps(request.response_schema, ensure_ascii=False)
        strict_schema_is_transmitted = self.json_mode and self.json_schema_mode
        system_prompt = request.system_prompt
        if self.embed_schema_in_prompt or not strict_schema_is_transmitted:
            system_prompt = (
                f"{system_prompt}\n\n"
                "Return one valid JSON object matching this JSON Schema exactly:\n"
                f"{schema_json}"
            )
        token_limit = self._effective_output_token_limit(request)
        body = (
            self._responses_request_body(
                system_prompt=system_prompt,
                user_prompt=request.user_prompt,
                response_schema=request.response_schema,
                token_limit=token_limit,
            )
            if self.api_mode == "responses_stream"
            else self._chat_completions_request_body(
                system_prompt=system_prompt,
                user_prompt=request.user_prompt,
                response_schema=request.response_schema,
                token_limit=token_limit,
            )
        )

        headers = {
            "Accept": (
                "text/event-stream"
                if self.api_mode == "responses_stream"
                else "application/json"
            ),
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response, retry_count = await self._post_with_retries(body, headers)
        try:
            output = self._parse_provider_response(response, request)
        except InvalidLLMOutputError as error:
            error.retry_count = retry_count
            raise
        input_tokens = self._usage_token(
            response,
            "input_tokens" if self.api_mode == "responses_stream" else "prompt_tokens",
        )
        output_tokens = self._usage_token(
            response,
            "output_tokens" if self.api_mode == "responses_stream" else "completion_tokens",
        )
        warnings = output.warnings
        if (
            token_limit is not None
            and output_tokens is not None
            and output_tokens > token_limit
        ):
            warnings = tuple(
                dict.fromkeys(
                    (*warnings, OUTPUT_TOKEN_LIMIT_NOT_ENFORCED_WARNING)
                )
            )
        return replace(
            output,
            retry_count=retry_count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            warnings=warnings,
        )

    def _chat_completions_request_body(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
        token_limit: int | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.json_mode:
            body["response_format"] = (
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "outreach_response",
                        "strict": True,
                        "schema": dict(response_schema),
                    },
                }
                if self.json_schema_mode
                else {"type": "json_object"}
            )
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.store is not None:
            body["store"] = self.store
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if token_limit is not None:
            # OpenAI-style reasoning models count hidden reasoning plus visible
            # output against ``max_completion_tokens``. Many compatible gateways
            # silently ignore the legacy ``max_tokens`` field for these models.
            token_limit_field = (
                "max_completion_tokens"
                if self.reasoning_effort is not None
                else "max_tokens"
            )
            body[token_limit_field] = token_limit
        return body

    def _responses_request_body(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
        token_limit: int | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": system_prompt}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_prompt}],
                },
            ],
            # The BridgeX Codex channel requires the Responses endpoint to stream.
            "stream": True,
        }
        if self.json_mode:
            text_format: dict[str, Any] = (
                {
                    "type": "json_schema",
                    "name": "outreach_response",
                    "strict": True,
                    "schema": dict(response_schema),
                }
                if self.json_schema_mode
                else {"type": "json_object"}
            )
            body["text"] = {"format": text_format}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.store is not None:
            body["store"] = self.store
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if token_limit is not None:
            body["max_output_tokens"] = token_limit
        return body

    def _effective_output_token_limit(self, request: LLMRequest) -> int | None:
        request_token_limit: int | None = None
        raw_request_token_limit = request.metadata.get(
            "request_max_output_tokens"
        )
        if raw_request_token_limit:
            try:
                request_token_limit = max(int(raw_request_token_limit), 1)
            except ValueError:
                request_token_limit = None
        if self.max_output_tokens is None:
            return request_token_limit
        if request_token_limit is None:
            return self.max_output_tokens
        return min(self.max_output_tokens, request_token_limit)

    async def _post_with_retries(
        self,
        body: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> tuple[httpx.Response, int]:
        deadline = monotonic() + self.timeout_seconds
        for attempt in range(self.max_retries + 1):
            remaining_seconds = deadline - monotonic()
            if remaining_seconds <= 0:
                raise LLMTimeoutError(
                    "compatible provider request exceeded its total deadline",
                    retry_count=attempt,
                )
            try:
                response = await asyncio.wait_for(
                    self._post(body, headers, remaining_seconds),
                    timeout=remaining_seconds,
                )
            except TimeoutError as error:
                if attempt == self.max_retries:
                    raise LLMTimeoutError(
                        "compatible provider request exceeded its total deadline",
                        retry_count=attempt,
                    ) from error
                await self._wait_before_retry(None, attempt, deadline)
                continue
            except httpx.TimeoutException as error:
                if attempt == self.max_retries:
                    raise LLMTimeoutError(
                        "compatible provider request timed out",
                        retry_count=attempt,
                    ) from error
                await self._wait_before_retry(None, attempt, deadline)
                continue
            except httpx.RequestError as error:
                if attempt == self.max_retries:
                    raise LLMProviderError(
                        "compatible provider network request failed",
                        retry_count=attempt,
                    ) from error
                await self._wait_before_retry(None, attempt, deadline)
                continue

            retryable_status = response.status_code == 429 or response.status_code >= 500
            if retryable_status and attempt < self.max_retries:
                await self._wait_before_retry(response, attempt, deadline)
                continue
            if response.status_code >= 400:
                diagnostics = self._provider_error_diagnostics(response)
                category = str(diagnostics["category"])
                raise LLMProviderError(
                    (
                        f"compatible provider returned HTTP {response.status_code} "
                        f"({category})"
                    ),
                    retry_count=attempt,
                    diagnostics=diagnostics,
                )
            stream_diagnostics = (
                self._responses_stream_error_diagnostics(response)
                if self.api_mode == "responses_stream"
                else None
            )
            if stream_diagnostics is not None:
                category = str(stream_diagnostics["category"])
                retryable_stream_error = category in {
                    "provider_unavailable",
                    "rate_or_quota_limited",
                    "request_rate_limited",
                    "token_rate_limited",
                }
                if retryable_stream_error and attempt < self.max_retries:
                    await self._wait_before_retry(response, attempt, deadline)
                    continue
                raise LLMProviderError(
                    f"compatible provider stream failed ({category})",
                    retry_count=attempt,
                    diagnostics=stream_diagnostics,
                )
            return response, attempt

        raise LLMProviderError(
            "compatible provider request failed",
            retry_count=self.max_retries,
        )

    async def _post(
        self,
        body: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> httpx.Response:
        if self._client is not None:
            return await self._client.post(
                self.endpoint,
                json=body,
                headers=headers,
                timeout=timeout_seconds,
            )

        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            return await client.post(self.endpoint, json=body, headers=headers)

    async def _wait_before_retry(
        self,
        response: httpx.Response | None,
        attempt: int,
        deadline: float,
    ) -> None:
        retry_after = self._retry_after_seconds(response)
        exponential = min(
            self.retry_backoff_base_seconds * (2**attempt),
            self.retry_backoff_max_seconds,
        )
        delay = min(
            retry_after if retry_after is not None else exponential,
            self.retry_backoff_max_seconds,
        )
        remaining = deadline - monotonic()
        if remaining <= delay:
            raise LLMTimeoutError(
                "compatible provider retry budget exceeded its total deadline",
                retry_count=attempt,
            )
        if delay > 0:
            await asyncio.sleep(delay)

    @staticmethod
    def _retry_after_seconds(response: httpx.Response | None) -> float | None:
        if response is None:
            return None
        value = response.headers.get("Retry-After")
        if value is None:
            return None
        try:
            return max(float(value), 0.0)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError):
                return None
            now = datetime.now(UTC)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            return max((retry_at - now).total_seconds(), 0.0)

    @classmethod
    def _provider_error_diagnostics(
        cls,
        response: httpx.Response,
    ) -> dict[str, object]:
        """Return useful error metadata without retaining raw provider text."""

        error_type: str | None = None
        error_code: str | None = None
        error_message: str | None = None
        try:
            payload = cast(object, response.json())
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                error_type = cls._safe_error_identifier(error.get("type"))
                error_code = cls._safe_error_identifier(error.get("code"))
                raw_message = error.get("message")
                if isinstance(raw_message, str):
                    error_message = raw_message

        category = cls._provider_error_category(
            response.status_code,
            error_type,
            error_code,
        )
        diagnostics: dict[str, object] = {
            "http_status": response.status_code,
            "category": category,
        }
        if error_type is not None:
            diagnostics["provider_error_type"] = error_type
        if error_code is not None:
            diagnostics["provider_error_code"] = error_code
        rate_limit_scope = cls._rate_limit_scope(error_message)
        if rate_limit_scope is not None:
            diagnostics["rate_limit_scope"] = rate_limit_scope
        retry_after = cls._retry_after_seconds(response)
        if retry_after is not None:
            diagnostics["retry_after_seconds"] = round(retry_after, 3)
        elif (retry_hint := cls._retry_hint_seconds(error_message)) is not None:
            diagnostics["retry_after_hint_seconds"] = retry_hint
        rate_limit_headers = {
            header: value[:100]
            for header in cls._SAFE_RATE_LIMIT_HEADERS
            if (
                (value := response.headers.get(header)) is not None
                and cls._is_safe_header_value(value)
            )
        }
        if rate_limit_headers:
            diagnostics["rate_limit_headers"] = rate_limit_headers
        return diagnostics

    @classmethod
    def _responses_stream_error_diagnostics(
        cls,
        response: httpx.Response,
    ) -> dict[str, object] | None:
        """Extract a privacy-safe error from a successful HTTP SSE envelope."""

        for event in cls._responses_stream_events(response, strict=False):
            event_type = event.get("type")
            error_value = event.get("error")
            if event_type == "response.failed":
                response_value = event.get("response")
                if isinstance(response_value, dict):
                    error_value = response_value.get("error")
            if event_type not in {"error", "response.failed"} or not isinstance(
                error_value,
                dict,
            ):
                continue

            error_type = cls._safe_error_identifier(error_value.get("type"))
            error_code = cls._safe_error_identifier(error_value.get("code"))
            error_message_value = error_value.get("message")
            error_message = (
                error_message_value if isinstance(error_message_value, str) else None
            )
            diagnostics: dict[str, object] = {
                "http_status": response.status_code,
                "category": cls._provider_error_category(
                    response.status_code,
                    error_type,
                    error_code,
                ),
            }
            if error_type is not None:
                diagnostics["provider_error_type"] = error_type
            if error_code is not None:
                diagnostics["provider_error_code"] = error_code
            if (scope := cls._rate_limit_scope(error_message)) is not None:
                diagnostics["rate_limit_scope"] = scope
            if (retry_hint := cls._retry_hint_seconds(error_message)) is not None:
                diagnostics["retry_after_hint_seconds"] = retry_hint
            return diagnostics
        return None

    @staticmethod
    def _safe_error_identifier(value: object) -> str | None:
        if not isinstance(value, str):
            return None
        normalized = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", normalized):
            return None
        return normalized

    @staticmethod
    def _is_safe_header_value(value: str) -> bool:
        return (
            0 < len(value) <= 100
            and all(character.isprintable() for character in value)
            and "\r" not in value
            and "\n" not in value
        )

    @staticmethod
    def _provider_error_category(
        status_code: int,
        error_type: str | None,
        error_code: str | None,
    ) -> str:
        identifiers = " ".join(
            item.casefold() for item in (error_type, error_code) if item
        )
        if any(
            marker in identifiers
            for marker in (
                "insufficient_quota",
                "quota_exceeded",
                "billing",
                "credit",
            )
        ):
            return "quota_exhausted"
        if any(
            marker in identifiers
            for marker in (
                "server_is_overloaded",
                "service_unavailable",
                "server_error",
                "overloaded",
            )
        ):
            return "provider_unavailable"
        if status_code == 429:
            if any(marker in identifiers for marker in ("token", "tpm")):
                return "token_rate_limited"
            if any(marker in identifiers for marker in ("request", "rpm", "rate_limit")):
                return "request_rate_limited"
            return "rate_or_quota_limited"
        if "rate_limit" in identifiers:
            if any(marker in identifiers for marker in ("token", "tpm")):
                return "token_rate_limited"
            return "request_rate_limited"
        if status_code in {401, 403}:
            return "authentication_or_permission"
        if status_code >= 500:
            return "provider_unavailable"
        return "provider_http_error"

    @staticmethod
    def _rate_limit_scope(message: str | None) -> str | None:
        if not message:
            return None
        normalized = message.casefold()
        if "tokens per minute" in normalized or re.search(
            r"\btpm\b",
            normalized,
        ):
            return "tokens_per_minute"
        if "requests per minute" in normalized or re.search(
            r"\brpm\b",
            normalized,
        ):
            return "requests_per_minute"
        if "tokens per day" in normalized or re.search(r"\btpd\b", normalized):
            return "tokens_per_day"
        if "requests per day" in normalized or re.search(r"\brpd\b", normalized):
            return "requests_per_day"
        if "concurr" in normalized:
            return "concurrency"
        return None

    @staticmethod
    def _retry_hint_seconds(message: str | None) -> float | None:
        if not message:
            return None
        match = re.search(
            r"(?:try\s+again|retry)[^0-9]{0,40}"
            r"(?P<value>\d+(?:\.\d+)?)\s*"
            r"(?P<unit>milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\b",
            message,
            re.IGNORECASE,
        )
        if match is None:
            return None
        value = float(match.group("value"))
        unit = match.group("unit").casefold()
        if unit in {"millisecond", "milliseconds", "ms"}:
            value /= 1_000
        elif unit in {"minute", "minutes", "min", "mins", "m"}:
            value *= 60
        elif unit in {"hour", "hours", "hr", "hrs", "h"}:
            value *= 3_600
        return round(max(value, 0.0), 3)

    def _parse_provider_response(
        self,
        response: httpx.Response,
        request: LLMRequest,
    ) -> LLMOutput:
        if self.api_mode == "responses_stream":
            return self._parse_responses_stream_response(response, request)
        return self._parse_chat_completions_response(response, request)

    def _parse_chat_completions_response(
        self,
        response: httpx.Response,
        request: LLMRequest,
    ) -> LLMOutput:
        try:
            envelope_value = cast(object, response.json())
        except ValueError as error:
            raise InvalidLLMOutputError("provider response is not JSON") from error

        envelope = self._expect_mapping(envelope_value, "provider response")
        choices = envelope.get("choices")
        if not isinstance(choices, list) or not choices:
            raise InvalidLLMOutputError("provider response has no choices")

        choice = self._expect_mapping(cast(object, choices[0]), "provider choice")
        message = self._expect_mapping(choice.get("message"), "provider message")
        content = message.get("content")
        if not isinstance(content, str):
            raise InvalidLLMOutputError("provider message content is not text")
        return self._parse_output_content(content, request)

    def _parse_responses_stream_response(
        self,
        response: httpx.Response,
        request: LLMRequest,
    ) -> LLMOutput:
        events = self._responses_stream_events(response, strict=True)
        completed_response: Mapping[str, object] | None = None
        deltas: list[str] = []
        for event in events:
            event_type = event.get("type")
            if event_type == "response.output_text.delta":
                delta = event.get("delta")
                if isinstance(delta, str):
                    deltas.append(delta)
            elif event_type == "response.completed":
                response_value = event.get("response")
                if isinstance(response_value, dict):
                    completed_response = response_value

        content = (
            self._responses_output_text(completed_response)
            if completed_response is not None
            else None
        )
        if content is None and deltas:
            content = "".join(deltas)
        if content is None:
            raise InvalidLLMOutputError("provider response stream has no output text")
        return self._parse_output_content(content, request)

    def _parse_output_content(
        self,
        content: str,
        request: LLMRequest,
    ) -> LLMOutput:
        try:
            output_value = cast(object, json.loads(content))
        except json.JSONDecodeError as error:
            raise InvalidLLMOutputError("provider content is not valid JSON") from error

        output = self._expect_mapping(output_value, "provider content")
        draft = self._expect_mapping(output.get("draft"), "draft")
        if request.metadata.get("compact_response") == "true":
            return LLMOutput(
                subject=self._expect_optional_string(
                    draft.get("subject"),
                    "draft.subject",
                ),
                body=self._expect_string(draft.get("body"), "draft.body"),
                suppressed=self._expect_boolean(
                    draft.get("suppressed"),
                    "draft.suppressed",
                ),
                angle="",
                value_sentence="",
                rationale="",
                cta=self._expect_string(output.get("cta"), "cta"),
                facts_used=self._expect_facts(output.get("facts_used")),
                provider=self.provider,
                model=self.model,
            )
        readiness = self._expect_mapping(output.get("send_readiness"), "send_readiness")
        strategy = self._expect_mapping(output.get("strategy"), "strategy")
        return LLMOutput(
            subject=self._expect_optional_string(draft.get("subject"), "draft.subject"),
            body=self._expect_string(draft.get("body"), "draft.body"),
            suppressed=self._expect_boolean(draft.get("suppressed"), "draft.suppressed"),
            send_readiness=self._expect_string(readiness.get("status"), "send_readiness.status"),
            readiness_recommendation=self._expect_string(
                readiness.get("recommendation"), "send_readiness.recommendation"
            ),
            readiness_reasons=self._expect_string_list(
                readiness.get("reasons"), "send_readiness.reasons"
            ),
            required_actions=self._expect_string_list(
                readiness.get("required_actions"),
                "send_readiness.required_actions",
            ),
            angle=self._expect_string(strategy.get("angle"), "strategy.angle"),
            value_sentence=self._expect_string(
                strategy.get("value_sentence"), "strategy.value_sentence"
            ),
            rationale=self._expect_string(strategy.get("rationale"), "strategy.rationale"),
            cta=self._expect_string(strategy.get("cta"), "strategy.cta"),
            facts_used=self._expect_facts(output.get("facts_used")),
            assumptions=self._expect_string_list(output.get("assumptions"), "assumptions"),
            missing_information=self._expect_string_list(
                output.get("missing_information"), "missing_information"
            ),
            conflicts=self._expect_string_list(output.get("conflicts"), "conflicts"),
            warnings=self._expect_string_list(output.get("warnings"), "warnings"),
            provider=self.provider,
            model=self.model,
        )

    def _usage_token(self, response: httpx.Response, field: str) -> int | None:
        usage_value: object = None
        if self.api_mode == "responses_stream":
            for event in self._responses_stream_events(response, strict=False):
                if event.get("type") != "response.completed":
                    continue
                response_value = event.get("response")
                if isinstance(response_value, dict):
                    usage_value = response_value.get("usage")
        else:
            try:
                envelope = self._expect_mapping(
                    cast(object, response.json()),
                    "provider response",
                )
            except (ValueError, InvalidLLMOutputError):
                return None
            usage_value = envelope.get("usage")
        if not isinstance(usage_value, dict):
            return None
        value = usage_value.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    @staticmethod
    def _responses_output_text(
        completed_response: Mapping[str, object],
    ) -> str | None:
        output_value = completed_response.get("output")
        if not isinstance(output_value, list):
            return None
        texts: list[str] = []
        for output_item in output_value:
            if not isinstance(output_item, dict):
                continue
            content_value = output_item.get("content")
            if not isinstance(content_value, list):
                continue
            for content_item in content_value:
                if not isinstance(content_item, dict):
                    continue
                if content_item.get("type") != "output_text":
                    continue
                text_value = content_item.get("text")
                if isinstance(text_value, str):
                    texts.append(text_value)
        return "".join(texts) if texts else None

    @classmethod
    def _responses_stream_events(
        cls,
        response: httpx.Response,
        *,
        strict: bool,
    ) -> tuple[Mapping[str, object], ...]:
        events: list[Mapping[str, object]] = []
        for line in response.text.splitlines():
            if not line.startswith("data:"):
                continue
            raw_event = line[5:].strip()
            if not raw_event or raw_event == "[DONE]":
                continue
            try:
                event_value = cast(object, json.loads(raw_event))
            except json.JSONDecodeError as error:
                if strict:
                    raise InvalidLLMOutputError(
                        "provider response stream contains invalid JSON"
                    ) from error
                continue
            if not isinstance(event_value, dict):
                if strict:
                    raise InvalidLLMOutputError(
                        "provider response stream event must be an object"
                    )
                continue
            events.append(event_value)
        if strict and not events:
            raise InvalidLLMOutputError("provider response stream has no events")
        return tuple(events)

    @staticmethod
    def _build_endpoint(
        base_url: str,
        api_mode: Literal["chat_completions", "responses_stream"] = "chat_completions",
    ) -> str:
        normalized = base_url.strip().rstrip("/")
        parsed = urlsplit(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("LLM_BASE_URL must be a valid http(s) URL")
        if parsed.query or parsed.fragment:
            raise ValueError("LLM_BASE_URL must not contain a query or fragment")
        endpoint_suffix = (
            "/responses"
            if api_mode == "responses_stream"
            else "/chat/completions"
        )
        if normalized.endswith(endpoint_suffix):
            return normalized
        for known_suffix in ("/chat/completions", "/responses"):
            if normalized.endswith(known_suffix):
                normalized = normalized[: -len(known_suffix)]
                break
        return f"{normalized}{endpoint_suffix}"

    @staticmethod
    def _expect_mapping(value: object, field: str) -> Mapping[str, object]:
        if not isinstance(value, dict):
            raise InvalidLLMOutputError(f"{field} must be an object")
        return cast(Mapping[str, object], value)

    @staticmethod
    def _expect_string(value: object, field: str) -> str:
        if not isinstance(value, str):
            raise InvalidLLMOutputError(f"{field} must be a string")
        return value

    @staticmethod
    def _expect_optional_string(value: object, field: str) -> str | None:
        if value is None or isinstance(value, str):
            return value
        raise InvalidLLMOutputError(f"{field} must be a string or null")

    @staticmethod
    def _expect_boolean(value: object, field: str) -> bool:
        if not isinstance(value, bool):
            raise InvalidLLMOutputError(f"{field} must be a boolean")
        return value

    @classmethod
    def _expect_string_list(cls, value: object, field: str) -> tuple[str, ...]:
        if not isinstance(value, list):
            raise InvalidLLMOutputError(f"{field} must be an array")
        return tuple(cls._expect_string(item, field) for item in value)

    @classmethod
    def _expect_facts(cls, value: object) -> tuple[LLMFact, ...]:
        if not isinstance(value, list):
            raise InvalidLLMOutputError("facts_used must be an array")
        facts: list[LLMFact] = []
        for value_item in value:
            item = cls._expect_mapping(value_item, "facts_used item")
            facts.append(
                LLMFact(
                    fact=cls._expect_string(item.get("fact"), "facts_used.fact"),
                    source_field=cls._expect_string(
                        item.get("source_field"), "facts_used.source_field"
                    ),
                )
            )
        return tuple(facts)
