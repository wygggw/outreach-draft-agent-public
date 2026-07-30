"""Provider-neutral LLM interface and a deterministic local fake."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol


@dataclass(frozen=True)
class LLMRequest:
    """Provider-neutral generation input.

    Real provider adapters can translate these fields to their own SDK or HTTP
    format without changing the API or service layer.
    """

    system_prompt: str
    user_prompt: str
    response_schema: Mapping[str, Any]
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMFact:
    """A normalized fact with a trace back to a request field."""

    fact: str
    source_field: str


@dataclass(frozen=True)
class LLMOutput:
    """Normalized structured result produced by an LLM adapter."""

    subject: str | None
    body: str
    angle: str
    rationale: str
    cta: str
    suppressed: bool = False
    send_readiness: str = "ready_for_review"
    readiness_recommendation: str = "Complete human review before sending."
    readiness_reasons: tuple[str, ...] = ()
    required_actions: tuple[str, ...] = ()
    value_sentence: str = "The supplied context supports a human-reviewed draft."
    facts_used: tuple[LLMFact, ...] = ()
    assumptions: tuple[str, ...] = ()
    missing_information: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    provider: str = "unknown"
    model: str = "unknown"
    retry_count: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMClient(Protocol):
    """Small interface implemented by fake and future real providers."""

    async def generate(self, request: LLMRequest) -> LLMOutput:
        """Generate one structured outreach draft."""


class LLMProviderError(RuntimeError):
    """A provider call failed without a valid result."""

    def __init__(
        self,
        message: str,
        *,
        retry_count: int = 0,
        diagnostics: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_count = retry_count
        self.diagnostics = dict(diagnostics or {})


class LLMTimeoutError(LLMProviderError):
    """A provider call exceeded its configured deadline."""


class InvalidLLMOutputError(LLMProviderError):
    """A provider returned content that violates the service contract."""


class FakeLLMMode(StrEnum):
    """Behaviors available for deterministic tests."""

    SUCCESS = "success"
    FAILURE = "failure"
    TIMEOUT = "timeout"


class FakeLLM:
    """Deterministic development double that never makes a network request.

    It validates application plumbing only. Its text is deliberately labelled
    as unvalidated and must not be used as the stage-A quality baseline.
    """

    provider = "fake"

    def __init__(
        self,
        *,
        model: str = "fake-model",
        mode: FakeLLMMode = FakeLLMMode.SUCCESS,
    ) -> None:
        self.model = model
        self.mode = mode

    async def generate(self, request: LLMRequest) -> LLMOutput:
        """Return a repeatable value or immediately simulate a provider error."""

        if self.mode is FakeLLMMode.TIMEOUT:
            raise LLMTimeoutError("simulated provider timeout")
        if self.mode is FakeLLMMode.FAILURE:
            raise LLMProviderError("simulated provider failure")

        channel = request.metadata["channel"]
        contact_name = request.metadata.get("contact_name") or "there"
        sender_company = request.metadata["sender_company"]
        product = request.metadata["product"]
        target_company = request.metadata["target_company"]
        reference_material_count = int(request.metadata.get("reference_material_count", "0"))
        readiness = request.metadata.get("send_readiness", "ready_for_review")
        sender_name = request.metadata.get("sender_name") or ""

        if readiness == "not_recommended":
            subject = None
            body = (
                "INTERNAL NO-SEND: the supplied product boundary and target-company "
                "context indicate a material mismatch. Verify an approved upstream use case "
                "before generating recipient-facing outreach."
            )
            angle = "Stop drafting until the material mismatch is resolved"
            value_sentence = "No supported recipient value is established in the supplied data."
            cta = "Verify approved evidence that resolves the mismatch."
            suppressed = True
        else:
            subject = f"{product} and {target_company}" if channel == "email" else None
            introduction = (
                f"I'm {sender_name} from {sender_company}."
                if sender_name
                else f"I'm reaching out from {sender_company}."
            )
            body = (
                f"Hi {contact_name},\n\n"
                f"{introduction} We provide {product}. Based on the supplied context, "
                "would a short approved overview be useful for assessing relevance?"
            )
            if request.metadata.get("experiment_variant") == "r33":
                body = (
                    f"Hi {contact_name},\n\n"
                    f"{introduction} We provide {product}. This development response "
                    "uses only the supplied company and offering context, and it does "
                    "not assume a current project, purchase, responsibility, or priority. "
                    f"The purpose is to let the recipient review the concrete {product} "
                    "scope before deciding whether any next step is relevant.\n\n"
                    f"Would reviewing the {product} scope be useful?"
                    + (
                        f"\n\nBest regards,\n{sender_name or sender_company}"
                        if channel == "email"
                        else ""
                    )
                )
            angle = f"Conservative {request.metadata.get('contact_role', 'unknown')} outreach angle"
            value_sentence = (
                f"The draft lets {target_company} assess whether {product} is relevant "
                "without assuming a need."
            )
            cta = (
                f"Would reviewing the {product} scope be useful?"
                if request.metadata.get("experiment_variant") == "r33"
                else "Would a short approved overview be useful for assessing relevance?"
            )
            suppressed = False

        missing = tuple(json.loads(request.metadata.get("analysis_missing_information", "[]")))
        if not request.metadata.get("contact_name") and "contact name" not in missing:
            missing = (*missing, "contact name")
        readiness_reasons = tuple(json.loads(request.metadata.get("analysis_reasons", "[]")))
        required_actions = tuple(
            json.loads(request.metadata.get("analysis_required_actions", "[]"))
        )

        warnings = [
            "Development-only FakeLLM output; not a sales-quality baseline.",
        ]
        if reference_material_count:
            warnings.append(
                f"{reference_material_count} reference material(s) were included "
                "in the prompt, but FakeLLM did not interpret their meaning."
            )

        return LLMOutput(
            subject=subject,
            body=body,
            angle=angle,
            rationale=(
                "Stage-C deterministic routing selected the policy modules; FakeLLM "
                "only verifies the API contract and hard gates."
            ),
            cta=cta,
            suppressed=suppressed,
            send_readiness=readiness,
            readiness_recommendation=(
                "Do not send; resolve the listed mismatch."
                if readiness == "not_recommended"
                else "Review the draft and listed gaps before sending."
            ),
            readiness_reasons=readiness_reasons,
            required_actions=required_actions,
            value_sentence=value_sentence,
            facts_used=(
                LLMFact(fact=sender_company, source_field="sender_company.name"),
                LLMFact(fact=product, source_field="product.name"),
                LLMFact(fact=target_company, source_field="target_company.name"),
            ),
            assumptions=(),
            missing_information=missing,
            conflicts=(),
            warnings=tuple(warnings),
            provider=self.provider,
            model=self.model,
        )
