"""Stage-C role, match, readiness, and CTA routing tests."""

from copy import deepcopy
from typing import Any

from outreach_agent.analysis import (
    ContactRole,
    CtaLevel,
    InteractionCommitment,
    MatchStatus,
    analyze_request,
    select_r34_cta_level,
)
from outreach_agent.schemas import OutreachRequest, SendReadinessStatus


def complete_payload() -> dict[str, Any]:
    return {
        "channel": "email",
        "stage": "first_touch",
        "language": "English",
        "sender": {"name": "Eva", "title": "Account Manager"},
        "sender_company": {
            "name": "RheinPak BioMaterials",
            "description": "A fictional bioprocess-materials company.",
        },
        "product": {
            "name": "RheinPak SU Bag",
            "description": "A sterile single-use research and bioprocess bag.",
            "proof_points": ["Manufactured at an ISO 13485-certified site."],
        },
        "target_company": {
            "name": "Bergwald Bioprocess",
            "description": "A German development company adding a pilot-scale suite.",
        },
        "contact": {
            "name": "Thomas Adler",
            "title": "Head of Strategic Procurement",
            "current_company": "Bergwald Bioprocess",
        },
    }


def test_classifies_procurement_and_selects_first_touch_cta() -> None:
    analysis = analyze_request(OutreachRequest.model_validate(complete_payload()))

    assert analysis.contact_role is ContactRole.PROCUREMENT
    assert analysis.match_status is MatchStatus.SUPPORTED_CANDIDATE
    assert analysis.send_readiness is SendReadinessStatus.READY_FOR_REVIEW
    assert analysis.cta_level is CtaLevel.RELEVANCE_CHECK
    assert analysis.evidence_signals[1].source_field == "contact.title"


def test_explicit_r_and_d_title_outweighs_partnership_responsibility() -> None:
    payload = complete_payload()
    payload["contact"] = {
        "name": "Maya Chen",
        "title": "R&D Director",
        "current_company": "Bergwald Bioprocess",
        "known_responsibilities": [
            "Early process development",
            "External technical partnerships",
        ],
    }

    analysis = analyze_request(OutreachRequest.model_validate(payload))

    assert analysis.contact_role is ContactRole.R_AND_D


def test_material_research_to_gmp_mismatch_is_hard_gated() -> None:
    payload = complete_payload()
    payload["channel"] = "linkedin"
    payload["product"] = {
        "name": "BenchForm Screen",
        "description": "Research-use-only early research formulation screening.",
        "limitations": ["Not designed for GMP manufacturing or clinical batch release."],
        "proof_points": ["Designed only for early research formulation screening."],
    }
    payload["target_company"] = {
        "name": "GulfVantage Biomanufacturing",
        "description": "Focused on GMP clinical and commercial manufacturing services.",
    }
    payload["contact"] = {
        "name": "Sara Al Mansouri",
        "title": "Chief Executive Officer",
        "current_company": "GulfVantage Biomanufacturing",
    }

    analysis = analyze_request(OutreachRequest.model_validate(payload))

    assert analysis.contact_role is ContactRole.C_LEVEL
    assert analysis.match_status is MatchStatus.MATERIAL_MISMATCH
    assert analysis.send_readiness is SendReadinessStatus.NOT_RECOMMENDED
    assert analysis.cta_level is CtaLevel.INTERNAL_VERIFICATION


def test_company_identity_conflict_requires_review() -> None:
    payload = complete_payload()
    payload["contact"]["current_company"] = "Another Company"

    analysis = analyze_request(OutreachRequest.model_validate(payload))

    assert analysis.send_readiness is SendReadinessStatus.REVIEW_REQUIRED
    assert analysis.conflicts == ("contact.current_company conflicts with target_company.name",)


def test_profile_snapshot_company_and_title_conflicts_are_all_exposed() -> None:
    payload = complete_payload()
    payload["contact"]["current_company"] = "Vela Therapeutics"
    payload["contact"]["title"] = "Supply Chain Manager"
    payload["contact"]["profile_snapshot"] = {
        "source": "approved_profile_snapshot",
        "name": "Thomas Adler",
        "title": "Director of Procurement",
        "current_company": "Bergwald Bioprocess",
    }

    analysis = analyze_request(OutreachRequest.model_validate(payload))

    assert analysis.send_readiness is SendReadinessStatus.REVIEW_REQUIRED
    assert analysis.cta_level is CtaLevel.SCOPE_CHECK
    assert analysis.conflicts == (
        (
            "contact.current_company conflicts with "
            "contact.profile_snapshot.current_company"
        ),
        "contact.title conflicts with contact.profile_snapshot.title",
    )
    assert "contact.current_company" in analysis.required_actions[0]
    assert "contact.profile_snapshot.current_company" in analysis.required_actions[0]
    assert "contact.title" in analysis.required_actions[0]
    assert "contact.profile_snapshot.title" in analysis.required_actions[0]


def test_follow_up_without_interaction_history_needs_information() -> None:
    payload = complete_payload()
    payload["stage"] = "follow_up"

    analysis = analyze_request(OutreachRequest.model_validate(payload))

    assert analysis.send_readiness is SendReadinessStatus.NEEDS_MORE_INFORMATION
    assert "documented prior interaction" in analysis.missing_information
    assert analysis.cta_level is CtaLevel.SCOPE_CHECK


def test_unknown_role_with_name_and_company_is_accepted_conservatively() -> None:
    payload = deepcopy(complete_payload())
    payload["contact"] = {
        "name": "Rafael Costa",
        "current_company": "Bergwald Bioprocess",
    }

    request = OutreachRequest.model_validate(payload)
    analysis = analyze_request(request)

    assert analysis.contact_role is ContactRole.UNKNOWN
    assert analysis.send_readiness is SendReadinessStatus.NEEDS_MORE_INFORMATION
    assert analysis.cta_level is CtaLevel.SCOPE_CHECK


def test_r34_distinguishes_agreed_review_from_requested_material() -> None:
    review_payload = deepcopy(complete_payload())
    review_payload["stage"] = "follow_up"
    review_payload["interaction_history"] = [
        {
            "event_type": "call",
            "note": (
                "Olivia agreed to review a one-page sprint outline before "
                "selecting a manufacturing partner."
            ),
        }
    ]
    review_request = OutreachRequest.model_validate(review_payload)
    review_analysis = analyze_request(review_request)

    material_payload = deepcopy(complete_payload())
    material_payload["stage"] = "follow_up"
    material_payload["interaction_history"] = [
        {
            "event_type": "email",
            "note": (
                "Amir asked Mei to follow up the next week with a map of "
                "laboratory coverage. No meeting time was agreed."
            ),
        }
    ]
    material_request = OutreachRequest.model_validate(material_payload)
    material_analysis = analyze_request(material_request)

    assert review_analysis.commitment_level is InteractionCommitment.REVIEW_AGREED
    assert (
        select_r34_cta_level(review_request, review_analysis)
        is CtaLevel.SCHEDULE_AGREED_REVIEW
    )
    assert (
        material_analysis.commitment_level
        is InteractionCommitment.MATERIAL_REQUESTED
    )
    assert (
        select_r34_cta_level(material_request, material_analysis)
        is CtaLevel.DELIVER_REQUESTED_MATERIAL
    )


def test_r34_public_webinar_question_is_not_a_private_commitment() -> None:
    payload = deepcopy(complete_payload())
    payload["channel"] = "linkedin"
    payload["stage"] = "follow_up"
    payload["interaction_history"] = [
        {
            "event_type": "webinar_question",
            "note": (
                "李雯在公开线上研讨会中询问低样品量条件下如何观察早期聚集趋势；"
                "双方没有进行一对一会议。"
            ),
        }
    ]
    request = OutreachRequest.model_validate(payload)
    analysis = analyze_request(request)

    assert analysis.commitment_level is InteractionCommitment.NO_INTERACTION
    assert select_r34_cta_level(request, analysis) is CtaLevel.RELEVANCE_CHECK


def test_r34_paused_request_is_no_longer_an_active_material_commitment() -> None:
    payload = deepcopy(complete_payload())
    payload["stage"] = "re_engagement"
    payload["interaction_history"] = [
        {
            "event_type": "email",
            "note": (
                "Hana requested a non-binding quote, then later said the "
                "sourcing review had been paused."
            ),
        }
    ]
    request = OutreachRequest.model_validate(payload)
    analysis = analyze_request(request)

    assert analysis.commitment_level is InteractionCommitment.NO_INTERACTION
    assert select_r34_cta_level(request, analysis) is CtaLevel.RESOURCE_OFFER
