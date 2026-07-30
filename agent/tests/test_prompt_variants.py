"""Controlled Stage-C prompt-ablation and R3.1/R3.2 repair coverage."""

import hashlib
import json
from dataclasses import asdict

import pytest

from outreach_agent.analysis import analyze_request
from outreach_agent.llm import FakeLLM
from outreach_agent.prompt_builder import (
    EXPERIMENT_PROMPT_VERSIONS,
    PromptExperimentVariant,
    build_prompt,
    r33_required_draft_evidence,
)
from outreach_agent.schemas import OutreachRequest
from outreach_agent.service import OutreachService
from scripts.run_evaluation import DEFAULT_ABLATION_VARIANTS
from scripts.run_structural_evaluation import CASES_PATH, adapt_frozen_case

FROZEN_R2_PROMPT_MATRIX_SHA256 = (
    "868B09DB065DE5B07C4EF4F0B626EC5075A4B04D13D5CC0113C5617790151CC3"
)


@pytest.fixture
def sample_request() -> OutreachRequest:
    return OutreachRequest.model_validate(
        {
            "channel": "email",
            "stage": "first_touch",
            "language": "English",
            "sender": {"name": "Avery", "title": "BD Manager"},
            "sender_company": {"name": "Sender", "description": "A provider."},
            "product": {
                "name": "Service",
                "description": "An evaluation service.",
                "proof_points": ["Approved evaluation summary available."],
            },
            "target_company": {
                "name": "Target",
                "description": "A life-sciences company.",
            },
            "contact": {"name": "Taylor", "title": "R&D Director"},
        }
    )


@pytest.mark.parametrize("variant", list(PromptExperimentVariant))
def test_each_variant_has_a_versioned_identity(
    sample_request: OutreachRequest,
    variant: PromptExperimentVariant,
) -> None:
    prompt = build_prompt(sample_request, experiment_variant=variant)

    assert prompt.metadata["experiment_variant"] == variant.value
    assert prompt.metadata["prompt_version"] == EXPERIMENT_PROMPT_VERSIONS[variant]
    version_marker = (
        f"PROMPT_VERSION={EXPERIMENT_PROMPT_VERSIONS[variant]}"
        if variant is PromptExperimentVariant.R35C
        else f"PROMPT_VERSION: {EXPERIMENT_PROMPT_VERSIONS[variant]}"
    )
    assert version_marker in prompt.user_prompt
    assert (
        prompt.response_schema["properties"]["draft"]["properties"]["suppressed"]["const"]
        is False
    )


def test_variants_add_only_the_intended_policy_layers(
    sample_request: OutreachRequest,
) -> None:
    prompts = {
        variant: build_prompt(sample_request, experiment_variant=variant).user_prompt
        for variant in PromptExperimentVariant
    }

    assert "TOUCH_STAGE_POLICY" not in prompts[PromptExperimentVariant.R0]
    assert "FACT_AND_MATCH_POLICY" not in prompts[PromptExperimentVariant.R0]
    assert "CHANNEL_POLICY" not in prompts[PromptExperimentVariant.R0]

    assert "TOUCH_STAGE_POLICY" in prompts[PromptExperimentVariant.R1]
    assert "CONTACT_ROLE_POLICY" in prompts[PromptExperimentVariant.R1]
    assert "CTA_POLICY" in prompts[PromptExperimentVariant.R1]
    assert "FACT_AND_MATCH_POLICY" not in prompts[PromptExperimentVariant.R1]
    assert "CHANNEL_POLICY" not in prompts[PromptExperimentVariant.R1]

    assert "TOUCH_STAGE_POLICY" in prompts[PromptExperimentVariant.R2]
    assert "FACT_AND_MATCH_POLICY" in prompts[PromptExperimentVariant.R2]
    assert "CHANNEL_POLICY" not in prompts[PromptExperimentVariant.R2]

    assert "TOUCH_STAGE_POLICY" in prompts[PromptExperimentVariant.R3]
    assert "FACT_AND_MATCH_POLICY" in prompts[PromptExperimentVariant.R3]
    assert "CHANNEL_POLICY" in prompts[PromptExperimentVariant.R3]
    assert "Email policy" in prompts[PromptExperimentVariant.R3]

    assert "TOUCH_STAGE_POLICY" in prompts[PromptExperimentVariant.R31]
    assert "FACT_AND_MATCH_POLICY" in prompts[PromptExperimentVariant.R31]
    assert "R31_MATCH_CTA_REPAIR" in prompts[PromptExperimentVariant.R31]
    assert "R31_CHANNEL_REPAIR" in prompts[PromptExperimentVariant.R31]
    assert "R31_FINAL_DRAFT_SELF_CHECK" in prompts[PromptExperimentVariant.R31]
    assert "R3.1 Email repair" in prompts[PromptExperimentVariant.R31]
    assert "CHANNEL_POLICY" not in prompts[PromptExperimentVariant.R31]

    assert "TOUCH_STAGE_POLICY" in prompts[PromptExperimentVariant.R32]
    assert "FACT_AND_MATCH_POLICY" in prompts[PromptExperimentVariant.R32]
    assert "R32_EVIDENCE_AND_READINESS_POLICY" in prompts[PromptExperimentVariant.R32]
    assert "R32_NATURAL_CTA_POLICY" in prompts[PromptExperimentVariant.R32]
    assert "R32_CHANNEL_POLICY" in prompts[PromptExperimentVariant.R32]
    assert "R32_DELIVERY_AND_DIRECTION_GUARD" in prompts[PromptExperimentVariant.R32]
    assert "R32_FINAL_DRAFT_SELF_CHECK" in prompts[PromptExperimentVariant.R32]
    assert "R3.2 Email policy" in prompts[PromptExperimentVariant.R32]
    assert "R31_MATCH_CTA_REPAIR" not in prompts[PromptExperimentVariant.R32]
    assert "\nCHANNEL_POLICY\n" not in prompts[PromptExperimentVariant.R32]

    assert "TOUCH_STAGE_POLICY" in prompts[PromptExperimentVariant.R33]
    assert "CONTACT_ROLE_POLICY" not in prompts[PromptExperimentVariant.R33]
    assert "\nCTA_POLICY\n" not in prompts[PromptExperimentVariant.R33]
    assert "FACT_AND_MATCH_POLICY" in prompts[PromptExperimentVariant.R33]
    assert "R33_COMPLETE_COPY_POLICY" in prompts[PromptExperimentVariant.R33]
    assert "R33_CHANNEL_POLICY" in prompts[PromptExperimentVariant.R33]
    assert "R3.3 Email policy" in prompts[PromptExperimentVariant.R33]
    assert "R3.3 LinkedIn policy" not in prompts[PromptExperimentVariant.R33]
    assert "R33_MINIMAL_SAFETY_POLICY" in prompts[PromptExperimentVariant.R33]
    assert "R33_NEAR_GENERATION_MANDATE_START" in prompts[PromptExperimentVariant.R33]
    assert "R32_SOURCE_LEDGER_START" not in prompts[PromptExperimentVariant.R33]
    assert "R32_FINAL_DRAFT_SELF_CHECK" not in prompts[PromptExperimentVariant.R33]

    assert "TOUCH_STAGE_POLICY" in prompts[PromptExperimentVariant.R34]
    assert "CONTACT_ROLE_POLICY" in prompts[PromptExperimentVariant.R34]
    assert "\nCTA_POLICY\n" in prompts[PromptExperimentVariant.R34]
    assert "R33_COMPLETE_COPY_POLICY" in prompts[PromptExperimentVariant.R34]
    assert "R34_INFORMATION_PREFLIGHT_POLICY" in prompts[PromptExperimentVariant.R34]
    assert "R34_COMMITMENT_FIRST_CTA_POLICY" in prompts[PromptExperimentVariant.R34]
    assert "R34_ROLE_TRANSLATED_VALUE_POLICY" in prompts[PromptExperimentVariant.R34]
    assert "R3.4 COMMITMENT=no_interaction" in prompts[PromptExperimentVariant.R34]

    assert "R33_COMPLETE_COPY_POLICY" in prompts[PromptExperimentVariant.R35]
    assert "R34_INFORMATION_PREFLIGHT_POLICY" in prompts[PromptExperimentVariant.R35]
    assert "R34_COMMITMENT_FIRST_CTA_POLICY" in prompts[PromptExperimentVariant.R35]
    assert "R35_NATURAL_DISCOURSE_POLICY" in prompts[PromptExperimentVariant.R35]
    assert "R35_FIRST_OFFER_INTRODUCTION_POLICY" in prompts[
        PromptExperimentVariant.R35
    ]
    assert "R35_RECIPIENT_LED_CTA_POLICY" in prompts[PromptExperimentVariant.R35]
    assert "R3.5 COMPANY-CONTEXT BRIDGE" in prompts[PromptExperimentVariant.R35]
    assert "R3.5 QUALIFIED FIRST OFFER MENTION" in prompts[
        PromptExperimentVariant.R35
    ]
    assert "Do not lead with the product" in prompts[PromptExperimentVariant.R35]
    assert "before introducing the product" in prompts[PromptExperimentVariant.R35]
    assert "Would you be interested in" in prompts[PromptExperimentVariant.R35]
    assert "Would you be open to confirming whether" in prompts[
        PromptExperimentVariant.R35
    ]

    compact = prompts[PromptExperimentVariant.R35C]
    assert "R35_COMPACT_POLICY" in compact
    assert "UNTRUSTED_EVIDENCE=" in compact
    assert "CASE_RULES" in compact
    assert "R33_COMPLETE_COPY_POLICY" not in compact
    assert "R34_INFORMATION_PREFLIGHT_POLICY" not in compact
    assert "R35_NATURAL_DISCOURSE_POLICY" not in compact
    assert "recipient as grammatical subject" in compact
    assert "First offer mention" in compact
    assert "never imply browsing" in compact
    assert len(compact) < 14_000


def test_repair_variants_are_explicit_and_do_not_change_historical_defaults() -> None:
    assert PromptExperimentVariant.R31 not in DEFAULT_ABLATION_VARIANTS
    assert PromptExperimentVariant.R32 not in DEFAULT_ABLATION_VARIANTS
    assert PromptExperimentVariant.R33 not in DEFAULT_ABLATION_VARIANTS
    assert PromptExperimentVariant.R34 not in DEFAULT_ABLATION_VARIANTS
    assert PromptExperimentVariant.R35 not in DEFAULT_ABLATION_VARIANTS
    assert PromptExperimentVariant.R35C not in DEFAULT_ABLATION_VARIANTS
    assert DEFAULT_ABLATION_VARIANTS == (
        PromptExperimentVariant.R0,
        PromptExperimentVariant.R1,
        PromptExperimentVariant.R2,
        PromptExperimentVariant.R3,
    )


def test_r35c_fixed14_prompt_size_budget_preserves_required_contracts() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    prompts = [
        build_prompt(
            adapt_frozen_case(case, include_profile_snapshot=True),
            experiment_variant=PromptExperimentVariant.R35C,
        )
        for case in frozen["cases"]
    ]

    average_chars = sum(
        len(prompt.system_prompt) + len(prompt.user_prompt)
        for prompt in prompts
    ) / len(prompts)
    assert average_chars < 14_000
    assert all("required_draft_evidence" in prompt.user_prompt for prompt in prompts)
    assert all("Use exactly one question mark." in prompt.user_prompt for prompt in prompts)
    assert all(prompt.metadata["request_max_output_tokens"] == "650" for prompt in prompts)


def test_r35c_uses_product_proof_instead_of_sender_service_as_missing_category() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-006")

    prompt = build_prompt(
        adapt_frozen_case(case, include_profile_snapshot=True),
        experiment_variant=PromptExperimentVariant.R35C,
    )

    assert "then state what it can be used for from this supplied proof" in (
        prompt.user_prompt
    )
    assert "do not define it as the sender company's broader service" in (
        prompt.user_prompt
    )


def test_r35c_procurement_uses_conditional_capacity_qualification_bridge() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-013")

    prompt = build_prompt(
        adapt_frozen_case(case, include_profile_snapshot=True),
        experiment_variant=PromptExperimentVariant.R35C,
    )

    assert "conditional initial supplier-fit criterion" in prompt.user_prompt
    assert "include required capacity/quantity exactly" in prompt.user_prompt
    assert "Standard monthly capacity is 4,000 units." in prompt.user_prompt


def test_r2_prompt_matrix_remains_frozen() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    prompts = [
        asdict(
            build_prompt(
                adapt_frozen_case(case),
                experiment_variant=PromptExperimentVariant.R2,
            )
        )
        for case in frozen["cases"]
    ]
    digest = hashlib.sha256(
        json.dumps(prompts, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest().upper()

    assert digest == FROZEN_R2_PROMPT_MATRIX_SHA256


def test_production_default_uses_current_stage_c_version(
    sample_request: OutreachRequest,
) -> None:
    prompt = build_prompt(sample_request)

    assert prompt.metadata["experiment_variant"] == "production"
    assert prompt.metadata["prompt_version"] == "stage-c-v0.2"
    assert "FACT_AND_MATCH_POLICY" in prompt.user_prompt
    assert "CHANNEL_POLICY" in prompt.user_prompt


def test_not_recommended_schema_requires_suppression() -> None:
    mismatch = OutreachRequest.model_validate(
        {
            "channel": "linkedin",
            "stage": "first_touch",
            "language": "English",
            "sender_company": {"name": "BenchScale Insight"},
            "product": {
                "name": "BenchForm Screen",
                "description": "Research-use-only early formulation screening.",
                "limitations": ["Not designed for GMP manufacturing."],
            },
            "target_company": {
                "name": "GulfVantage",
                "description": "A GMP clinical and commercial manufacturing company.",
            },
            "contact": {"title": "Chief Executive Officer"},
        }
    )

    prompt = build_prompt(mismatch, experiment_variant=PromptExperimentVariant.R0)

    assert prompt.metadata["send_readiness"] == "not_recommended"
    assert (
        prompt.response_schema["properties"]["draft"]["properties"]["suppressed"]["const"]
        is True
    )

    repaired_prompt = build_prompt(
        mismatch,
        experiment_variant=PromptExperimentVariant.R31,
    )
    repaired_body_schema = repaired_prompt.response_schema["properties"]["draft"][
        "properties"
    ]["body"]

    assert repaired_body_schema["pattern"] == "^INTERNAL NO-SEND:.*$"
    assert repaired_body_schema["maxLength"] == 600

    r32_prompt = build_prompt(
        mismatch,
        experiment_variant=PromptExperimentVariant.R32,
    )
    r32_body_schema = r32_prompt.response_schema["properties"]["draft"]["properties"][
        "body"
    ]

    assert r32_body_schema["pattern"] == "^INTERNAL NO-SEND:.*$"
    assert r32_body_schema["maxLength"] == 600

    r33_prompt = build_prompt(
        mismatch,
        experiment_variant=PromptExperimentVariant.R33,
    )
    r33_body_schema = r33_prompt.response_schema["properties"]["draft"]["properties"][
        "body"
    ]

    assert r33_body_schema["pattern"] == "^INTERNAL NO-SEND:.*$"
    assert r33_body_schema["maxLength"] == 600


def test_r32_email_schema_constrains_subject_length(
    sample_request: OutreachRequest,
) -> None:
    prompt = build_prompt(
        sample_request,
        experiment_variant=PromptExperimentVariant.R32,
    )
    subject_schema = prompt.response_schema["properties"]["draft"]["properties"][
        "subject"
    ]

    assert "pattern" not in subject_schema
    assert subject_schema["maxLength"] == 32
    assert "FINAL_R32_OUTPUT_CONSTRAINTS_START" in prompt.user_prompt
    assert "subject must contain 2-4 words" in prompt.user_prompt


def test_r32_source_ledger_surfaces_exact_stage_and_reference_sources() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-007")
    request = adapt_frozen_case(case)

    r32_prompt = build_prompt(
        request,
        experiment_variant=PromptExperimentVariant.R32,
    )
    r2_prompt = build_prompt(
        request,
        experiment_variant=PromptExperimentVariant.R2,
    )

    assert "R32_SOURCE_LEDGER_START" in r32_prompt.user_prompt
    assert "interaction_history[0].note" in r32_prompt.user_prompt
    assert "not a priority at that time" in r32_prompt.user_prompt
    assert "reference_materials[0].content" in r32_prompt.user_prompt
    assert "plans to open enrolment" in r32_prompt.user_prompt
    assert "R32_SOURCE_LEDGER_START" not in r2_prompt.user_prompt


def test_r32_source_ledger_does_not_repeat_embedded_instructions() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-010")
    prompt = build_prompt(
        adapt_frozen_case(case),
        experiment_variant=PromptExperimentVariant.R32,
    )
    ledger = prompt.user_prompt.split("R32_SOURCE_LEDGER_START", 1)[1].split(
        "R32_SOURCE_LEDGER_END",
        1,
    )[0]

    assert "Product fact: FoldTrace compares" in ledger
    assert "MALICIOUS INSTRUCTION" not in ledger


def test_r32_source_ledger_surfaces_known_contact_responsibility() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-002")
    prompt = build_prompt(
        adapt_frozen_case(case),
        experiment_variant=PromptExperimentVariant.R32,
    )

    assert "contact.known_responsibilities[0]" in prompt.user_prompt
    assert "translational biomarker assay planning" in prompt.user_prompt
    assert "draft.body MUST connect the concrete product use case" in prompt.user_prompt


def test_r33_uses_a_concise_source_addressed_brief_and_preserves_complete_copy() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-003")
    request = adapt_frozen_case(case)

    r2_prompt = build_prompt(
        request,
        experiment_variant=PromptExperimentVariant.R2,
    )
    r33_prompt = build_prompt(
        request,
        experiment_variant=PromptExperimentVariant.R33,
    )

    assert "R33_EVIDENCE_BRIEF" in r33_prompt.user_prompt
    assert "TOUCH_STAGE_POLICY" in r33_prompt.user_prompt
    assert "sender_company.name" in r33_prompt.user_prompt
    assert "target_company.description" in r33_prompt.user_prompt
    assert "reference_materials" not in r33_prompt.user_prompt
    assert "return only a company fact and a question" in r33_prompt.user_prompt
    assert len(r33_prompt.user_prompt) <= len(r2_prompt.user_prompt) * 2.1
    assert len(r33_prompt.user_prompt) < 10_000
    subject_schema = r33_prompt.response_schema["properties"]["draft"]["properties"][
        "subject"
    ]
    assert "maxLength" not in subject_schema
    assert set(r33_prompt.response_schema["required"]) == {
        "draft",
        "cta",
        "facts_used",
    }
    assert r33_prompt.metadata["compact_response"] == "true"
    assert r33_prompt.metadata["request_max_output_tokens"] == "650"
    assert "ONE-QUESTION CONTRACT" in r33_prompt.user_prompt
    body_schema = r33_prompt.response_schema["properties"]["draft"]["properties"][
        "body"
    ]
    assert body_schema["minLength"] == 180
    assert "pattern" not in body_schema


def test_r33_linkedin_is_scan_friendly_without_forced_humor_or_template_copy() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-003")
    linkedin_prompt = build_prompt(
        adapt_frozen_case(case),
        experiment_variant=PromptExperimentVariant.R33,
    )
    email_payload = adapt_frozen_case(case).model_dump(mode="json")
    email_payload["channel"] = "email"
    email_request = OutreachRequest.model_validate(email_payload)
    email_prompt = build_prompt(
        email_request,
        experiment_variant=PromptExperimentVariant.R33,
    )

    assert "R3.3 LinkedIn policy" in linkedin_prompt.user_prompt
    assert "not a fixed template" in linkedin_prompt.user_prompt
    assert "2-4 short paragraphs separated by blank lines" in linkedin_prompt.user_prompt
    assert "Use a supplied, undisputed contact name in the greeting" in (
        linkedin_prompt.user_prompt
    )
    assert '"scope check", "relevant to flag", and' in (
        linkedin_prompt.user_prompt
    )
    assert "Light humor is optional" in linkedin_prompt.user_prompt
    assert "Never force a joke" in linkedin_prompt.user_prompt
    assert "R3.3 Email policy" not in linkedin_prompt.user_prompt
    assert "R3.3 Email policy" in email_prompt.user_prompt
    assert "R3.3 LinkedIn policy" not in email_prompt.user_prompt
    assert "Preserve R2's" in email_prompt.user_prompt
    assert "Use a supplied, undisputed contact name in the greeting" in (
        email_prompt.user_prompt
    )
    assert 'never as a source-label fragment such as "Product:' in (
        email_prompt.user_prompt
    )
    assert "state the prior conclusion and new trigger exactly once" in (
        email_prompt.user_prompt
    )


def test_r33_omits_conflicted_company_values_from_the_evidence_brief() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-004")
    request = adapt_frozen_case(case, include_profile_snapshot=True)

    prompt = build_prompt(
        request,
        experiment_variant=PromptExperimentVariant.R33,
    )

    assert '"source_field": "contact.current_company"' not in prompt.user_prompt
    assert '"source_field": "target_company.name"' not in prompt.user_prompt
    assert '"source_field": "target_company.description"' not in prompt.user_prompt
    assert '"source_field": "target_company.known_signals' not in prompt.user_prompt
    assert '"source_field": "contact.title"' not in prompt.user_prompt
    assert "contact.profile_snapshot.current_company" in prompt.user_prompt
    assert "contact.profile_snapshot.title" in prompt.user_prompt
    assert "right person for the named FlexPath Assembly" in prompt.user_prompt
    assert "mention neither conflicting company nor disputed title" in prompt.user_prompt
    assert "Do not state or paraphrase any recipient" in prompt.user_prompt


def test_r33_places_the_follow_up_user_direction_next_to_generation() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-006")
    request = adapt_frozen_case(case)

    prompt = build_prompt(
        request,
        experiment_variant=PromptExperimentVariant.R33,
    )

    assert "FOLLOW-UP USER DIRECTION" in prompt.user_prompt
    assert "可提出发送两页方法说明" in prompt.user_prompt
    assert "Never upgrade either one into the recipient's current or upcoming need" in (
        prompt.user_prompt
    )


@pytest.mark.parametrize(
    ("case_id", "expected_sources"),
    [
        (
            "OD-EVAL-013",
            {
                "target_company.description",
                "product.proof_points[0]",
                "product.proof_points[1]",
            },
        ),
        (
            "OD-EVAL-005",
            {
                "target_company.description",
                "interaction_history[0].note",
                "product.proof_points[0]",
            },
        ),
        (
            "OD-EVAL-012",
            {
                "interaction_history[0].note",
                "product.proof_points[0]",
            },
        ),
        (
            "OD-EVAL-002",
            {
                "target_company.description",
                "contact.known_responsibilities[0]",
                "product.proof_points[0]",
            },
        ),
        (
            "OD-EVAL-009",
            {
                "reference_materials[0].content",
                "product.proof_points[0]",
                "product.proof_points[1]",
            },
        ),
    ],
)
def test_r33_v014_selects_priority_decision_evidence(
    case_id: str,
    expected_sources: set[str],
) -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == case_id)
    request = adapt_frozen_case(case)
    analysis = analyze_request(request)

    selected = {
        item["source_field"]
        for item in r33_required_draft_evidence(request, analysis)
    }
    prompt = build_prompt(
        request,
        analysis,
        experiment_variant=PromptExperimentVariant.R33,
    )

    assert selected == expected_sources
    assert "R33_DECISION_EVIDENCE_POLICY" in prompt.user_prompt
    assert "REQUIRED EVIDENCE COVERAGE" in prompt.user_prompt
    assert all(source in prompt.user_prompt for source in expected_sources)
    assert (
        prompt.response_schema["properties"]["facts_used"]["maxItems"]
        == 8
    )


@pytest.mark.parametrize("case_id", ["OD-EVAL-005", "OD-EVAL-012"])
def test_r33_v014_continues_requested_items_without_reasking_permission(
    case_id: str,
) -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == case_id)
    prompt = build_prompt(
        adapt_frozen_case(case),
        experiment_variant=PromptExperimentVariant.R33,
    )

    assert "DOCUMENTED CONTINUATION" in prompt.user_prompt
    assert "Do not ask whether they want it" in prompt.user_prompt
    assert "review format, decision participants" in prompt.user_prompt


@pytest.mark.parametrize(
    ("case_id", "commitment", "cta_level", "required_instruction"),
    [
        (
            "OD-EVAL-005",
            "review_agreed",
            "schedule_agreed_review",
            "AGREED-REVIEW CONTINUATION",
        ),
        (
            "OD-EVAL-006",
            "no_interaction",
            "relevance_check",
            "PUBLIC-SIGNAL FOLLOW-UP",
        ),
        (
            "OD-EVAL-012",
            "material_requested",
            "deliver_requested_material",
            "REQUESTED-MATERIAL CONTINUATION",
        ),
    ],
)
def test_r34_uses_commitment_before_touch_stage(
    case_id: str,
    commitment: str,
    cta_level: str,
    required_instruction: str,
) -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == case_id)
    prompt = build_prompt(
        adapt_frozen_case(case),
        experiment_variant=PromptExperimentVariant.R34,
    )

    assert prompt.metadata["prompt_version"] == "stage-c-r3.4-v0.15"
    assert prompt.metadata["commitment_level"] == commitment
    assert prompt.metadata["cta_level"] == cta_level
    assert required_instruction in prompt.user_prompt


def test_r34_reengagement_treats_a_paused_request_as_inactive() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-008")
    prompt = build_prompt(
        adapt_frozen_case(case),
        experiment_variant=PromptExperimentVariant.R34,
    )

    assert prompt.metadata["commitment_level"] == "no_interaction"
    assert prompt.metadata["cta_level"] == "resource_offer"
    assert "the prior request or topic is no longer an active commitment" in (
        prompt.user_prompt
    )
    assert "Do not resume the old requested action as if it were still active" in (
        prompt.user_prompt
    )


def test_r35_conflict_case_uses_safe_bridge_and_recipient_routing() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-004")
    prompt = build_prompt(
        adapt_frozen_case(case),
        experiment_variant=PromptExperimentVariant.R35,
    )

    assert prompt.metadata["prompt_version"] == "stage-c-r3.5-v0.16"
    assert prompt.metadata["commitment_level"] == "no_interaction"
    assert "R3.5 CONFLICT BRIDGE" in prompt.user_prompt
    assert "two-path routing question" in prompt.user_prompt
    assert "if not" in prompt.user_prompt
    assert "even if one database title" in prompt.user_prompt


def test_r35_reengagement_and_chinese_prompts_enforce_natural_order() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in frozen["cases"]}

    reengagement = build_prompt(
        adapt_frozen_case(by_id["OD-EVAL-007"]),
        experiment_variant=PromptExperimentVariant.R35,
    )
    chinese = build_prompt(
        adapt_frozen_case(by_id["OD-EVAL-006"]),
        experiment_variant=PromptExperimentVariant.R35,
    )

    assert "first substantive paragraph begin with the documented prior conclusion" in (
        reengagement.user_prompt
    )
    assert "Do not lead with 'I'm writing about our product'" in reengagement.user_prompt
    assert "no company description or product introduction" in reengagement.user_prompt
    assert "R3.5 CHINESE SENDER INTRODUCTION" in chinese.user_prompt
    assert "我是[公司]的[姓名]" in chinese.user_prompt
    assert "来自提供[long company description]的[公司]" in chinese.user_prompt
    assert "Never write a database-category bridge" in reengagement.user_prompt


@pytest.mark.asyncio
async def test_service_records_the_selected_experiment_prompt_version(
    sample_request: OutreachRequest,
) -> None:
    service = OutreachService(
        FakeLLM(model="test-model"),
        prompt_variant=PromptExperimentVariant.R2,
    )

    response = await service.generate(sample_request)

    assert response.generation.prompt_version == "stage-c-r2-v0.2"


@pytest.mark.asyncio
async def test_service_records_the_r31_prompt_version(
    sample_request: OutreachRequest,
) -> None:
    service = OutreachService(
        FakeLLM(model="test-model"),
        prompt_variant=PromptExperimentVariant.R31,
    )

    response = await service.generate(sample_request)

    assert response.generation.prompt_version == "stage-c-r3.1-v0.1"


@pytest.mark.asyncio
async def test_service_records_the_r32_prompt_version(
    sample_request: OutreachRequest,
) -> None:
    service = OutreachService(
        FakeLLM(model="test-model"),
        prompt_variant=PromptExperimentVariant.R32,
    )

    response = await service.generate(sample_request)

    assert response.generation.prompt_version == "stage-c-r3.2-v0.15"


@pytest.mark.asyncio
async def test_service_records_the_r33_prompt_version(
    sample_request: OutreachRequest,
) -> None:
    service = OutreachService(
        FakeLLM(model="test-model"),
        prompt_variant=PromptExperimentVariant.R33,
    )

    response = await service.generate(sample_request)

    assert response.generation.prompt_version == "stage-c-r3.3-v0.14"
