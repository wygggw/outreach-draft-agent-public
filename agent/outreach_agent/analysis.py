"""Conservative Stage-C routing analysis derived from caller-provided facts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from outreach_agent.schemas import (
    OutreachRequest,
    OutreachStage,
    SendReadinessStatus,
)


class ContactRole(StrEnum):
    """Role families supported by the Stage-A v0.3 know-how."""

    C_LEVEL = "c_level"
    BD_PARTNERSHIPS = "bd_partnerships"
    PROCUREMENT = "procurement"
    SUPPLY_CHAIN = "supply_chain"
    QUALITY = "quality"
    OPERATIONS = "operations_manufacturing"
    R_AND_D = "r_and_d_scientific"
    UNKNOWN = "unknown"


class MatchStatus(StrEnum):
    """Strength of the evidence for a company-product outreach angle."""

    SUPPORTED_CANDIDATE = "supported_candidate"
    CONDITIONAL = "conditional"
    INSUFFICIENT_INFORMATION = "insufficient_information"
    MATERIAL_MISMATCH = "material_mismatch"


class CtaLevel(StrEnum):
    """Evidence-sensitive next-action ladder from Stage A v0.3."""

    INTERNAL_VERIFICATION = "internal_verification"
    SCOPE_CHECK = "scope_check"
    RESOURCE_OFFER = "resource_offer"
    RELEVANCE_CHECK = "relevance_check"
    WORKING_SESSION = "working_session"
    COMPLETE_AGREED_ACTION = "complete_agreed_action"
    DELIVER_REQUESTED_MATERIAL = "deliver_requested_material"
    SCHEDULE_AGREED_REVIEW = "schedule_agreed_review"


class InteractionCommitment(StrEnum):
    """What the recipient has actually committed to, independent of touch stage."""

    NO_INTERACTION = "no_interaction"
    MATERIAL_REQUESTED = "material_requested"
    REVIEW_AGREED = "review_agreed"


@dataclass(frozen=True)
class EvidenceSignal:
    """One routing signal with a trace to its caller-provided source."""

    fact: str
    source_field: str


@dataclass(frozen=True)
class AgentAnalysis:
    """Deterministic analysis used to select Prompt policy and enforce hard gates."""

    contact_role: ContactRole
    match_status: MatchStatus
    cta_level: CtaLevel
    commitment_level: InteractionCommitment
    send_readiness: SendReadinessStatus
    evidence_signals: tuple[EvidenceSignal, ...]
    reasons: tuple[str, ...]
    required_actions: tuple[str, ...]
    missing_information: tuple[str, ...]
    conflicts: tuple[str, ...]

    def to_prompt_dict(self) -> dict[str, object]:
        """Return a compact JSON-ready representation for the model Prompt."""

        return {
            "contact_role": self.contact_role.value,
            "match_status": self.match_status.value,
            "cta_level": self.cta_level.value,
            "commitment_level": self.commitment_level.value,
            "send_readiness": self.send_readiness.value,
            "evidence_signals": [
                {"fact": item.fact, "source_field": item.source_field}
                for item in self.evidence_signals
            ],
            "reasons": list(self.reasons),
            "required_actions": list(self.required_actions),
            "missing_information": list(self.missing_information),
            "conflicts": list(self.conflicts),
        }


ROLE_PATTERNS: tuple[tuple[ContactRole, tuple[str, ...]], ...] = (
    (
        ContactRole.PROCUREMENT,
        ("procurement", "purchasing", "strategic sourcing", "einkauf", "buyer"),
    ),
    (
        ContactRole.SUPPLY_CHAIN,
        ("supply chain", "external supply", "logistics", "cold chain"),
    ),
    (
        ContactRole.QUALITY,
        ("quality assurance", "supplier quality", "quality control", " qa ", " qc "),
    ),
    (
        ContactRole.OPERATIONS,
        (
            "operations",
            "manufacturing",
            "technical operations",
            "tech ops",
            "msat",
            "process transfer",
        ),
    ),
    (
        ContactRole.BD_PARTNERSHIPS,
        (
            "business development",
            "strategic alliance",
            "alliances",
            "partnership",
            "licensing",
            "commercial",
        ),
    ),
    (
        ContactRole.R_AND_D,
        (
            "research",
            "r&d",
            "scientist",
            "scientific",
            "discovery",
            "translational",
            "protein engineering",
            "process development",
            "formulation",
            "analytical",
            "cmc",
            "研发",
            "科学",
        ),
    ),
)

C_LEVEL_PATTERNS = (
    "chief executive",
    "chief scientific",
    "chief operating",
    "chief business",
    "chief technology",
    "founder",
    "co-founder",
    "president",
    " ceo ",
    " cso ",
    " coo ",
    " cbo ",
    " cto ",
    "首席",
    "创始人",
)

RESEARCH_ONLY_TERMS = (
    "research-use-only",
    "research use only",
    "research-use only",
    "early research",
    "research formulation screening",
    "not designed for gmp",
    "not for gmp",
)

GMP_MANUFACTURING_TERMS = (
    "gmp clinical",
    "gmp manufacturing",
    "commercial manufacturing",
    "clinical batch release",
    "commercial batch release",
)


def analyze_request(request: OutreachRequest) -> AgentAnalysis:
    """Classify role, evidence strength, conflicts, readiness, and CTA level."""

    contact_role = classify_contact_role(request)
    commitment_level = classify_interaction_commitment(request)
    evidence = _collect_evidence_signals(request)
    conflicts = _find_conflicts(request)
    missing = _find_missing_information(request, contact_role)
    match_status = _classify_match(request, contact_role)
    readiness, reasons, actions = _classify_readiness(
        request=request,
        contact_role=contact_role,
        match_status=match_status,
        conflicts=conflicts,
        missing=missing,
    )
    cta_level = _select_cta_level(
        request,
        contact_role,
        readiness,
        conflicts,
    )
    return AgentAnalysis(
        contact_role=contact_role,
        match_status=match_status,
        cta_level=cta_level,
        commitment_level=commitment_level,
        send_readiness=readiness,
        evidence_signals=evidence,
        reasons=reasons,
        required_actions=actions,
        missing_information=missing,
        conflicts=conflicts,
    )


def classify_interaction_commitment(
    request: OutreachRequest,
) -> InteractionCommitment:
    """Classify only explicit recipient commitment, not the caller-selected stage label."""

    event_type = ""
    note = request.contact.relationship_notes or ""
    if request.interaction_history:
        latest = request.interaction_history[-1]
        event_type = latest.event_type.casefold()
        note = latest.note

    normalized = " ".join(note.casefold().split())
    if not normalized:
        return InteractionCommitment.NO_INTERACTION

    inactive_commitment_patterns = (
        (
            r"\b(?:review|project|request|work|sourcing)\b.{0,80}"
            r"\b(?:paused|on\s+hold|deferred|stopped|cancelled|canceled)\b"
        ),
        r"\bnot\s+(?:a\s+)?priority\b",
        r"\b(?:paused|on\s+hold|deferred|stopped|cancelled|canceled)\b",
        r"暂停|搁置|推迟|暂缓|不再优先",
    )
    if request.stage is OutreachStage.RE_ENGAGEMENT and any(
        re.search(pattern, normalized) for pattern in inactive_commitment_patterns
    ):
        return InteractionCommitment.NO_INTERACTION

    review_agreed_patterns = (
        r"\bagreed\s+to\s+(?:review|meet|discuss|join)\b",
        (
            r"\b(?:scheduled|booked|confirmed)\b.{0,80}"
            r"\b(?:review|call|meeting|session)\b"
        ),
        r"\bmeeting\s+time\s+was\s+agreed\b",
        r"同意.{0,12}(?:审阅|查看|讨论|开会)",
        r"约定.{0,12}(?:审阅|讨论|会议|通话)",
    )
    review_explicitly_not_agreed = bool(
        re.search(
            r"\bno\s+(?:meeting|review|call)\s+(?:time\s+)?was\s+agreed\b"
            r"|未.{0,8}(?:约定|确认).{0,8}(?:时间|会议|通话)",
            normalized,
        )
    )
    if not review_explicitly_not_agreed and any(
        re.search(pattern, normalized) for pattern in review_agreed_patterns
    ):
        return InteractionCommitment.REVIEW_AGREED

    requested_material_patterns = (
        r"\basked\b.{0,120}\b(?:follow\s+up|send|share|provide|forward)\b",
        r"\basked\s+for\b",
        r"\brequested\b",
        r"请.{0,30}(?:跟进|提供|发送|分享).{0,30}(?:资料|说明|地图|报告|文档)",
        r"希望.{0,20}(?:收到|查看).{0,20}(?:资料|说明|地图|报告|文档)",
    )
    if any(re.search(pattern, normalized) for pattern in requested_material_patterns):
        return InteractionCommitment.MATERIAL_REQUESTED

    if "webinar" in event_type or "研讨会" in event_type:
        return InteractionCommitment.NO_INTERACTION
    return InteractionCommitment.NO_INTERACTION


def select_r34_cta_level(
    request: OutreachRequest,
    analysis: AgentAnalysis,
) -> CtaLevel:
    """Select the R3.4 CTA from commitment first and touch stage second."""

    if analysis.send_readiness is SendReadinessStatus.NOT_RECOMMENDED:
        return CtaLevel.INTERNAL_VERIFICATION
    if analysis.conflicts or analysis.send_readiness is SendReadinessStatus.NEEDS_MORE_INFORMATION:
        return CtaLevel.SCOPE_CHECK
    if analysis.commitment_level is InteractionCommitment.REVIEW_AGREED:
        return CtaLevel.SCHEDULE_AGREED_REVIEW
    if analysis.commitment_level is InteractionCommitment.MATERIAL_REQUESTED:
        return CtaLevel.DELIVER_REQUESTED_MATERIAL
    if analysis.contact_role is ContactRole.UNKNOWN:
        return CtaLevel.SCOPE_CHECK
    if request.stage is OutreachStage.RE_ENGAGEMENT:
        return CtaLevel.RESOURCE_OFFER
    return CtaLevel.RELEVANCE_CHECK


def classify_contact_role(request: OutreachRequest) -> ContactRole:
    """Map supplied role text to a conservative Stage-A role family."""

    contact = request.contact
    identity_fields = (
        (contact.title, 10),
        (contact.headline, 5),
        (contact.department, 4),
        (contact.seniority, 1),
    )
    identity_text = _normalized_text(
        *(value for value, _weight in identity_fields)
    )
    if any(pattern in f" {identity_text} " for pattern in C_LEVEL_PATTERNS):
        return ContactRole.C_LEVEL

    identity_scores = {role: 0 for role, _patterns in ROLE_PATTERNS}
    for value, weight in identity_fields:
        padded = f" {_normalized_text(value)} "
        if not padded.strip():
            continue
        for role, patterns in ROLE_PATTERNS:
            if any(pattern in padded for pattern in patterns):
                identity_scores[role] += weight

    if any(identity_scores.values()):
        return _unique_highest_scoring_role(identity_scores)

    responsibility_scores = {role: 0 for role, _patterns in ROLE_PATTERNS}
    for responsibility in contact.known_responsibilities:
        padded = f" {_normalized_text(responsibility)} "
        for role, patterns in ROLE_PATTERNS:
            if any(pattern in padded for pattern in patterns):
                responsibility_scores[role] += 1
    return _unique_highest_scoring_role(responsibility_scores)


def _unique_highest_scoring_role(
    scores: dict[ContactRole, int],
) -> ContactRole:
    """Return a role only when the supplied evidence has one clear winner."""

    highest_score = max(scores.values(), default=0)
    if highest_score <= 0:
        return ContactRole.UNKNOWN
    winners = [role for role, score in scores.items() if score == highest_score]
    if len(winners) != 1:
        return ContactRole.UNKNOWN
    return winners[0]


def _classify_match(
    request: OutreachRequest,
    contact_role: ContactRole,
) -> MatchStatus:
    product_text = _normalized_text(
        request.product.name,
        request.product.description,
        *request.product.proof_points,
        *request.product.limitations,
    )
    target_text = _normalized_text(
        request.target_company.name,
        request.target_company.description,
        *request.target_company.known_signals,
    )
    research_only = any(term in product_text for term in RESEARCH_ONLY_TERMS)
    manufacturing_only = any(term in target_text for term in GMP_MANUFACTURING_TERMS)
    if research_only and manufacturing_only:
        return MatchStatus.MATERIAL_MISMATCH

    has_product_context = bool(request.product.description or request.product.proof_points)
    has_target_context = bool(
        request.target_company.description or request.target_company.known_signals
    )
    if not has_product_context or not has_target_context:
        return MatchStatus.INSUFFICIENT_INFORMATION
    if contact_role is ContactRole.UNKNOWN or not request.product.proof_points:
        return MatchStatus.CONDITIONAL
    return MatchStatus.SUPPORTED_CANDIDATE


def _classify_readiness(
    *,
    request: OutreachRequest,
    contact_role: ContactRole,
    match_status: MatchStatus,
    conflicts: tuple[str, ...],
    missing: tuple[str, ...],
) -> tuple[SendReadinessStatus, tuple[str, ...], tuple[str, ...]]:
    if match_status is MatchStatus.MATERIAL_MISMATCH:
        return (
            SendReadinessStatus.NOT_RECOMMENDED,
            ("The supplied product boundary and target-company context materially conflict.",),
            (
                "Verify an approved upstream research use case before generating recipient-facing outreach.",
            ),
        )
    if conflicts:
        snapshot_conflict = any(
            "contact.profile_snapshot." in conflict for conflict in conflicts
        )
        actions = (
            (
                (
                    "Verify the conflicting contact fields before sending: "
                    f"{', '.join(_conflict_source_fields(conflicts))}."
                ),
            )
            if snapshot_conflict
            else ("Resolve the listed conflict before sending.",)
        )
        return (
            SendReadinessStatus.REVIEW_REQUIRED,
            ("Caller-provided identity or company fields conflict.",),
            actions,
        )
    has_history = bool(request.interaction_history or request.contact.relationship_notes)
    if request.stage is not OutreachStage.FIRST_TOUCH and not has_history:
        return (
            SendReadinessStatus.NEEDS_MORE_INFORMATION,
            ("The selected touch stage has no supplied interaction record.",),
            ("Add the real prior interaction, conclusion, request, or promised action.",),
        )
    if match_status is MatchStatus.INSUFFICIENT_INFORMATION:
        return (
            SendReadinessStatus.NEEDS_MORE_INFORMATION,
            ("The supplied product or target-company context is too sparse to support a fit.",),
            ("Add approved product evidence and target-company context.",),
        )
    if contact_role is ContactRole.UNKNOWN:
        return (
            SendReadinessStatus.NEEDS_MORE_INFORMATION,
            ("The contact role is unknown, so role-specific personalization is unsupported.",),
            ("Confirm the contact's responsibility or use a conservative routing question.",),
        )
    if missing:
        return (
            SendReadinessStatus.REVIEW_REQUIRED,
            ("A draft is possible, but one or more useful evidence fields remain missing.",),
            ("Review the missing-information list before sending.",),
        )
    return (
        SendReadinessStatus.READY_FOR_REVIEW,
        ("The supplied identity, company, product, and role context support a reviewable draft.",),
        ("Complete human review before any sending action.",),
    )


def _select_cta_level(
    request: OutreachRequest,
    contact_role: ContactRole,
    readiness: SendReadinessStatus,
    conflicts: tuple[str, ...],
) -> CtaLevel:
    if readiness is SendReadinessStatus.NOT_RECOMMENDED:
        return CtaLevel.INTERNAL_VERIFICATION
    if any("contact.profile_snapshot." in conflict for conflict in conflicts):
        return CtaLevel.SCOPE_CHECK
    if readiness is SendReadinessStatus.NEEDS_MORE_INFORMATION:
        return CtaLevel.SCOPE_CHECK
    if request.stage is OutreachStage.FOLLOW_UP:
        return CtaLevel.COMPLETE_AGREED_ACTION
    if request.stage is OutreachStage.RE_ENGAGEMENT:
        return CtaLevel.RESOURCE_OFFER
    if contact_role is ContactRole.UNKNOWN:
        return CtaLevel.SCOPE_CHECK
    if request.product.approved_resources:
        return CtaLevel.RESOURCE_OFFER
    return CtaLevel.RELEVANCE_CHECK


def _collect_evidence_signals(
    request: OutreachRequest,
) -> tuple[EvidenceSignal, ...]:
    signals: list[EvidenceSignal] = []
    if request.target_company.description:
        signals.append(
            EvidenceSignal(
                fact=_evidence_text(request.target_company.description),
                source_field="target_company.description",
            )
        )
    if request.contact.title:
        signals.append(
            EvidenceSignal(
                fact=_evidence_text(request.contact.title),
                source_field="contact.title",
            )
        )
    elif request.contact.department:
        signals.append(
            EvidenceSignal(
                fact=_evidence_text(request.contact.department),
                source_field="contact.department",
            )
        )
    if request.product.proof_points:
        signals.append(
            EvidenceSignal(
                fact=_evidence_text(request.product.proof_points[0]),
                source_field="product.proof_points[0]",
            )
        )
    elif request.product.description:
        signals.append(
            EvidenceSignal(
                fact=_evidence_text(request.product.description),
                source_field="product.description",
            )
        )
    if request.interaction_history:
        event_index = len(request.interaction_history) - 1
        signals.append(
            EvidenceSignal(
                fact=_evidence_text(request.interaction_history[event_index].note),
                source_field=f"interaction_history[{event_index}].note",
            )
        )
    return tuple(signals[:6])


def _find_missing_information(
    request: OutreachRequest,
    contact_role: ContactRole,
) -> tuple[str, ...]:
    missing: list[str] = []
    if request.sender is None or not request.sender.name:
        missing.append("sender name")
    if not request.product.description and not request.product.proof_points:
        missing.append("approved product description or proof point")
    if not request.target_company.description and not request.target_company.known_signals:
        missing.append("target-company context or verified signal")
    if contact_role is ContactRole.UNKNOWN:
        missing.append("contact role or known responsibility")
    if (
        request.stage is not OutreachStage.FIRST_TOUCH
        and not request.interaction_history
        and not request.contact.relationship_notes
    ):
        missing.append("documented prior interaction")
    return tuple(missing)


def _find_conflicts(request: OutreachRequest) -> tuple[str, ...]:
    conflicts: list[str] = []
    contact = request.contact
    snapshot = contact.profile_snapshot
    contact_company = contact.current_company
    snapshot_company = snapshot.current_company if snapshot else None
    target_company = request.target_company.name

    company_sources_conflict = bool(
        contact_company
        and snapshot_company
        and (
            _canonical_company_name(contact_company)
            != _canonical_company_name(snapshot_company)
        )
    )
    if company_sources_conflict:
        conflicts.append(
            "contact.current_company conflicts with "
            "contact.profile_snapshot.current_company"
        )
    else:
        supplied_company = contact_company or snapshot_company
        supplied_company_field = (
            "contact.current_company"
            if contact_company
            else "contact.profile_snapshot.current_company"
        )
        if (
            supplied_company
            and target_company
            and (
                _canonical_company_name(supplied_company)
                != _canonical_company_name(target_company)
            )
        ):
            conflicts.append(
                f"{supplied_company_field} conflicts with target_company.name"
            )

    if (
        contact.title
        and snapshot
        and snapshot.title
        and (
            _canonical_contact_value(contact.title)
            != _canonical_contact_value(snapshot.title)
        )
    ):
        conflicts.append(
            "contact.title conflicts with contact.profile_snapshot.title"
        )
    return tuple(conflicts)


def _conflict_source_fields(conflicts: tuple[str, ...]) -> tuple[str, ...]:
    fields: list[str] = []
    for conflict in conflicts:
        fields.extend(part.strip() for part in conflict.split(" conflicts with "))
    return tuple(dict.fromkeys(fields))


def _canonical_company_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _canonical_contact_value(value: str) -> str:
    return re.sub(r"\W+", "", value.casefold(), flags=re.UNICODE)


def _normalized_text(*values: str | None) -> str:
    return " ".join(value.casefold() for value in values if value)


def _evidence_text(value: str) -> str:
    """Keep response evidence within the public FactReference bound."""

    return value if len(value) <= 2_000 else f"{value[:1_997]}..."
