"""Public request and response models for the draft API."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

ResponseListItem = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=2_000),
]
SOURCE_FIELD_PATTERN = r"^[A-Za-z_][A-Za-z0-9_.\[\]-]*$"
INTEGRATION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
IntegrationIdentifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=128,
        pattern=INTEGRATION_ID_PATTERN,
    ),
]


class Channel(StrEnum):
    """Supported outreach channels."""

    LINKEDIN = "linkedin"
    EMAIL = "email"


class OutreachStage(StrEnum):
    """Supported relationship stages."""

    FIRST_TOUCH = "first_touch"
    FOLLOW_UP = "follow_up"
    RE_ENGAGEMENT = "re_engagement"


class OutreachStrategy(StrEnum):
    """Published P0 strategy choices exposed by the Companies workspace."""

    AUTO = "auto"
    TECHNICAL_FIT = "technical_fit"
    PARTNERSHIP_EXPLORATION = "partnership_exploration"
    CONSERVATIVE_ICEBREAKER = "conservative_icebreaker"


class ToneProfile(StrEnum):
    """Bounded brand-voice choices publishable by an AI administrator."""

    CALM_PROFESSIONAL = "calm_professional"
    CONCISE_TECHNICAL = "concise_technical"
    WARM_EXPLORATORY = "warm_exploratory"


class LengthPreference(StrEnum):
    """Preferred draft length within the selected channel's hard limits."""

    COMPACT = "compact"
    BALANCED = "balanced"


class CtaPreference(StrEnum):
    """Preferred CTA shape, subject to deterministic stage and readiness gates."""

    RELEVANCE_QUESTION = "relevance_question"
    RESOURCE_OFFER = "resource_offer"
    SCOPE_CHECK = "scope_check"


class SendReadinessStatus(StrEnum):
    """Human-review gate applied before a draft can be considered sendable."""

    READY_FOR_REVIEW = "ready_for_review"
    REVIEW_REQUIRED = "review_required"
    NEEDS_MORE_INFORMATION = "needs_more_information"
    NOT_RECOMMENDED = "not_recommended"


class PreflightAction(StrEnum):
    """Explicit user choices offered before any model-backed drafting."""

    ADD_INFORMATION = "add_information"
    PREVIEW_TARGET_COMPANY_RESEARCH = "preview_target_company_research"
    VERIFY_CONTACT = "verify_contact"
    CONTINUE_CAUTIOUSLY = "continue_cautiously"
    STOP = "stop"


class StrictModel(BaseModel):
    """Base model that rejects unknown fields and trims string values."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CompanyProfile(StrictModel):
    """Minimal company information accepted by the current draft contract."""

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=8_000)
    region: str | None = Field(default=None, max_length=200)
    website: AnyHttpUrl | None = None
    known_signals: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("known_signals")
    @classmethod
    def validate_known_signals(cls, values: list[str]) -> list[str]:
        """Keep caller-provided company signals bounded and non-empty."""

        return _validate_bounded_text_list(values, "known signals")


class TargetCompanyProfile(StrictModel):
    """Target-company context, which may be unknown for URL-only cases."""

    name: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=8_000)
    region: str | None = Field(default=None, max_length=200)
    website: AnyHttpUrl | None = None
    known_signals: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("known_signals")
    @classmethod
    def validate_known_signals(cls, values: list[str]) -> list[str]:
        """Keep caller-provided company signals bounded and non-empty."""

        return _validate_bounded_text_list(values, "known signals")


class SenderProfile(StrictModel):
    """Optional identity of the person on whose behalf the draft is written."""

    name: str | None = Field(default=None, max_length=200)
    title: str | None = Field(default=None, max_length=300)


class ProductProfile(StrictModel):
    """Product or service offered by the sender."""

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=8_000)
    proof_points: list[str] = Field(default_factory=list, max_length=20)
    limitations: list[str] = Field(default_factory=list, max_length=20)
    approved_resources: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("proof_points", "limitations", "approved_resources")
    @classmethod
    def validate_product_lists(cls, values: list[str]) -> list[str]:
        """Reject empty or excessively long product evidence."""

        return _validate_bounded_text_list(values, "product list values")


class ContactProfileSnapshot(StrictModel):
    """Caller-supplied profile snapshot kept separate from database fields."""

    source: str | None = Field(default=None, max_length=200)
    name: str | None = Field(default=None, max_length=200)
    title: str | None = Field(default=None, max_length=300)
    current_company: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def validate_snapshot_has_identity(self) -> "ContactProfileSnapshot":
        """Reject an empty source wrapper that cannot support comparison."""

        if not any((self.name, self.title, self.current_company)):
            raise ValueError(
                "profile_snapshot must provide name, title, or current_company"
            )
        return self


class ContactProfile(StrictModel):
    """Known contact data.

    The minimum contract is either a LinkedIn profile URL or enough existing
    role context to make a conservative draft. A title/headline is sufficient;
    otherwise department plus seniority/responsibility context is required.
    """

    linkedin_url: AnyHttpUrl | None = None
    name: str | None = Field(default=None, max_length=200)
    title: str | None = Field(default=None, max_length=300)
    headline: str | None = Field(default=None, max_length=500)
    department: str | None = Field(default=None, max_length=200)
    seniority: str | None = Field(default=None, max_length=100)
    current_company: str | None = Field(default=None, max_length=200)
    region: str | None = Field(default=None, max_length=200)
    bio: str | None = Field(default=None, max_length=4_000)
    known_responsibilities: list[str] = Field(default_factory=list, max_length=20)
    relationship_notes: str | None = Field(default=None, max_length=4_000)
    source: str | None = Field(default=None, max_length=200)
    profile_snapshot: ContactProfileSnapshot | None = None

    @field_validator("linkedin_url")
    @classmethod
    def validate_linkedin_host(cls, value: AnyHttpUrl | None) -> AnyHttpUrl | None:
        """Ensure the LinkedIn URL field does not accept an unrelated website."""

        if value is None:
            return value
        host = (value.host or "").lower()
        if host != "linkedin.com" and not host.endswith(".linkedin.com"):
            raise ValueError("linkedin_url must use a linkedin.com host")
        return value

    @field_validator("known_responsibilities")
    @classmethod
    def validate_responsibilities(cls, values: list[str]) -> list[str]:
        """Reject empty or excessively long responsibility values."""

        return _validate_bounded_text_list(values, "known responsibilities")

    @model_validator(mode="after")
    def validate_minimum_identity(self) -> "ContactProfile":
        """Require a URL or existing data that identifies the contact's role."""

        has_direct_role = bool(self.title or self.headline)
        has_composite_role = bool(
            self.department and (self.seniority or self.known_responsibilities)
        )
        has_conservative_identity = bool(self.name and self.current_company)
        if self.linkedin_url is None and not (
            has_direct_role or has_composite_role or has_conservative_identity
        ):
            raise ValueError(
                "provide linkedin_url, title/headline, or department plus "
                "seniority/known_responsibilities, or name plus current_company"
            )
        return self


class InteractionEvent(StrictModel):
    """One caller-supplied record of a real prior interaction."""

    date: str | None = Field(default=None, max_length=50)
    event_type: str = Field(min_length=1, max_length=100)
    note: str = Field(min_length=1, max_length=4_000)


class PublishedAgentConfiguration(StrictModel):
    """Bounded, published AI settings resolved by the BridgeX backend."""

    tone_profile: ToneProfile
    length_preference: LengthPreference
    cta_preference: CtaPreference


class IntegrationContext(StrictModel):
    """Trusted IDs resolved by the BridgeX backend, never by browser text input.

    The object is optional so existing standalone clients remain compatible. When it is
    present, every identity/configuration reference is required and immutable for the
    duration of one generation request.
    """

    workspace_id: IntegrationIdentifier
    sender_profile_id: IntegrationIdentifier
    company_id: IntegrationIdentifier
    contact_id: IntegrationIdentifier
    strategy_id: OutreachStrategy
    agent_config_version_id: IntegrationIdentifier
    agent_config: PublishedAgentConfiguration
    material_ids: list[IntegrationIdentifier] = Field(default_factory=list, max_length=5)

    @field_validator("material_ids")
    @classmethod
    def validate_material_ids(cls, values: list[str]) -> list[str]:
        """Reject duplicate material references before any content is resolved."""

        if len(set(values)) != len(values):
            raise ValueError("material_ids must be unique")
        return values


class ReferenceMaterial(StrictModel):
    """Text extracted from one caller-provided reference file."""

    material_id: IntegrationIdentifier | None = None
    source_name: str = Field(min_length=1, max_length=255)
    media_type: str = Field(min_length=1, max_length=100)
    content: str = Field(min_length=1, max_length=50_000)


class ResearchPreviewRequest(StrictModel):
    """Bounded request for previewing public target-company sources."""

    company_name: str = Field(min_length=1, max_length=200)
    website: AnyHttpUrl | None = None
    scope: Literal["target_company"] = "target_company"
    query_context: str | None = Field(default=None, max_length=500)
    max_results: int = Field(default=5, ge=1, le=10)


class ResearchResult(StrictModel):
    """One public search result shown to a human before generation."""

    title: str = Field(min_length=1, max_length=500)
    url: AnyHttpUrl
    snippet: str = Field(default="", max_length=2_000)
    source_type: Literal["official_website", "public_web"]
    confidence: Literal["high", "needs_review"]
    selected: bool = False


class ResearchPreviewResponse(StrictModel):
    """Source-traceable search preview that is not automatically trusted."""

    status: Literal["completed"]
    provider: str = Field(min_length=1, max_length=100)
    query: str = Field(min_length=1, max_length=1_000)
    results: list[ResearchResult] = Field(max_length=10)
    warnings: list[ResponseListItem] = Field(max_length=20)


class ResearchStatusResponse(StrictModel):
    """Availability information used to enable or disable the Demo control."""

    enabled: bool
    provider: str = Field(min_length=1, max_length=100)
    supported_scopes: list[Literal["target_company"]] = Field(max_length=5)
    message: str = Field(min_length=1, max_length=500)


class OutreachRequest(StrictModel):
    """Draft-generation request contract for the technical skeleton."""

    channel: Channel
    stage: OutreachStage
    language: str = Field(default="English", min_length=2, max_length=100)
    sender: SenderProfile | None = None
    sender_company: CompanyProfile
    product: ProductProfile
    target_company: TargetCompanyProfile
    contact: ContactProfile
    interaction_history: list[InteractionEvent] = Field(default_factory=list, max_length=50)
    compliance_constraints: list[str] = Field(default_factory=list, max_length=20)
    user_instruction: str | None = Field(default=None, max_length=4_000)
    reference_materials: list[ReferenceMaterial] = Field(default_factory=list, max_length=5)
    integration_context: IntegrationContext | None = None

    @field_validator("compliance_constraints")
    @classmethod
    def validate_compliance_constraints(cls, values: list[str]) -> list[str]:
        """Keep explicit caller constraints bounded and non-empty."""

        return _validate_bounded_text_list(values, "compliance constraints")

    @model_validator(mode="after")
    def validate_reference_material_total(self) -> "OutreachRequest":
        """Bound combined prompt size even when callers provide text directly."""

        total_characters = sum(len(item.content) for item in self.reference_materials)
        if total_characters > 100_000:
            raise ValueError("reference materials must contain at most 100000 characters")

        if self.integration_context is not None:
            expected_ids = self.integration_context.material_ids
            resolved_ids = [
                item.material_id
                for item in self.reference_materials
                if item.material_id is not None
            ]
            if len(resolved_ids) != len(self.reference_materials):
                raise ValueError(
                    "integrated reference materials must include material_id"
                )
            if len(set(resolved_ids)) != len(resolved_ids):
                raise ValueError("reference material_ids must be unique")
            if set(expected_ids) != set(resolved_ids):
                raise ValueError(
                    "integration_context.material_ids must match resolved reference "
                    "materials"
                )
        return self


class Draft(StrictModel):
    """Channel-specific draft content."""

    subject: str | None = Field(default=None, max_length=300)
    body: str = Field(min_length=1, max_length=20_000)
    suppressed: bool = False


class StrategySummary(StrictModel):
    """Concise, user-facing strategy explanation without hidden reasoning."""

    angle: str = Field(min_length=1, max_length=1_000)
    value_sentence: str = Field(min_length=1, max_length=2_000)
    rationale: str = Field(min_length=1, max_length=2_000)
    cta: str = Field(min_length=1, max_length=1_000)


class SendReadiness(StrictModel):
    """Sending recommendation and the actions a human reviewer must take."""

    status: SendReadinessStatus
    recommendation: str = Field(min_length=1, max_length=2_000)
    reasons: list[ResponseListItem] = Field(max_length=100)
    required_actions: list[ResponseListItem] = Field(max_length=100)


class PreflightOption(StrictModel):
    """One transparent pre-generation action and whether it is currently usable."""

    action: PreflightAction
    available: bool
    recommended: bool
    requires_user_confirmation: bool
    reason: str = Field(min_length=1, max_length=1_000)


class GenerationMetadata(StrictModel):
    """Traceable generation metadata safe to return to callers."""

    provider: str
    model: str
    prompt_version: str
    request_id: str = Field(min_length=1, max_length=64)
    duration_ms: int = Field(ge=0)
    retry_count: int = Field(ge=0, le=100)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    strategy_id: OutreachStrategy | None = None
    agent_config_version_id: IntegrationIdentifier | None = None


class FactReference(StrictModel):
    """A returned fact paired with the request field that supports it."""

    fact: ResponseListItem
    source_field: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=500,
            pattern=SOURCE_FIELD_PATTERN,
        ),
    ]


class AgentAnalysisSummary(StrictModel):
    """Deterministic routing analysis that is separate from model prose."""

    contact_role: str = Field(min_length=1, max_length=100)
    match_status: str = Field(min_length=1, max_length=100)
    cta_level: str = Field(min_length=1, max_length=100)
    commitment_level: str = Field(min_length=1, max_length=100)
    evidence_signals: list[FactReference] = Field(max_length=20)


class OutreachPreflightResponse(StrictModel):
    """Deterministic readiness result returned before a user chooses to generate."""

    send_readiness: SendReadiness
    analysis: AgentAnalysisSummary
    missing_information: list[ResponseListItem] = Field(max_length=100)
    conflicts: list[ResponseListItem] = Field(max_length=100)
    requires_user_choice: bool
    options: list[PreflightOption] = Field(min_length=1, max_length=10)


class OutreachResponse(StrictModel):
    """Structured result returned to a Portal or another API client."""

    channel: Channel
    stage: OutreachStage
    language: str
    draft: Draft
    send_readiness: SendReadiness
    strategy: StrategySummary
    analysis: AgentAnalysisSummary
    facts_used: list[FactReference] = Field(max_length=100)
    assumptions: list[ResponseListItem] = Field(max_length=100)
    missing_information: list[ResponseListItem] = Field(max_length=100)
    conflicts: list[ResponseListItem] = Field(max_length=100)
    warnings: list[ResponseListItem] = Field(max_length=100)
    generation: GenerationMetadata


class HealthResponse(StrictModel):
    """Health endpoint response."""

    status: str


class ExtractedMaterialResponse(StrictModel):
    """Safe, inspectable result for one uploaded file."""

    filename: str
    format: str
    media_type: str
    character_count: int = Field(ge=1)
    content: str = Field(min_length=1, max_length=50_000)


class MaterialExtractionResponse(StrictModel):
    """Result returned by the standalone material extraction endpoint."""

    materials: list[ExtractedMaterialResponse] = Field(min_length=1, max_length=5)
    total_character_count: int = Field(ge=1, le=100_000)


def _validate_bounded_text_list(values: list[str], label: str) -> list[str]:
    """Shared validation for caller-provided lists that enter a Prompt."""

    for value in values:
        if not value.strip():
            raise ValueError(f"{label} must not contain empty values")
        if len(value) > 1_000:
            raise ValueError(f"each {label} value must be at most 1000 characters")
    return values
