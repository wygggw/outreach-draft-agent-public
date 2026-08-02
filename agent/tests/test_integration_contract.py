"""Companies integration contract tests for trusted IDs and strategy policy."""

import pytest
from pydantic import ValidationError

from outreach_agent.prompt_builder import build_prompt
from outreach_agent.schemas import OutreachRequest


def integrated_payload() -> dict[str, object]:
    """Return a minimal fictional request with backend-resolved references."""

    return {
        "channel": "linkedin",
        "stage": "first_touch",
        "language": "English",
        "sender": {"name": "Jordan Lee", "title": "Business Development Manager"},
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
            "known_signals": ["Published an early research program."],
        },
        "contact": {
            "name": "Alex Morgan",
            "title": "R&D Director",
            "current_company": "Target Therapeutics",
        },
        "reference_materials": [
            {
                "material_id": "mat_001",
                "source_name": "approved-overview.txt",
                "media_type": "text/plain",
                "content": "Approved fictional material for an early research workflow.",
            }
        ],
        "integration_context": {
            "workspace_id": "ws_001",
            "sender_profile_id": "sender_001",
            "company_id": "company_001",
            "contact_id": "contact_001",
            "strategy_id": "technical_fit",
            "agent_config_version_id": "cfg_2026_08_02_v1",
            "agent_config": {
                "tone_profile": "concise_technical",
                "length_preference": "compact",
                "cta_preference": "relevance_question",
            },
            "material_ids": ["mat_001"],
        },
    }


def test_integrated_request_accepts_complete_backend_context() -> None:
    request = OutreachRequest.model_validate(integrated_payload())

    assert request.integration_context is not None
    assert request.integration_context.strategy_id.value == "technical_fit"
    assert request.reference_materials[0].material_id == "mat_001"


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("workspace_id", "contains spaces"),
        ("strategy_id", "invent_anything"),
        ("agent_config_version_id", "../private-config"),
    ],
)
def test_integrated_request_rejects_untrusted_identifiers(
    field: str,
    bad_value: str,
) -> None:
    payload = integrated_payload()
    integration_context = payload["integration_context"]
    assert isinstance(integration_context, dict)
    integration_context[field] = bad_value

    with pytest.raises(ValidationError):
        OutreachRequest.model_validate(payload)


def test_integrated_request_requires_exact_resolved_material_ids() -> None:
    payload = integrated_payload()
    integration_context = payload["integration_context"]
    assert isinstance(integration_context, dict)
    integration_context["material_ids"] = ["mat_other"]

    with pytest.raises(ValidationError, match="must match resolved reference materials"):
        OutreachRequest.model_validate(payload)


def test_strategy_is_authorized_but_internal_ids_do_not_enter_model_context() -> None:
    request = OutreachRequest.model_validate(integrated_payload())

    prompt = build_prompt(request)
    authorized = prompt.user_prompt.split("AUTHORIZED_WRITING_REQUEST_START", 1)[1].split(
        "AUTHORIZED_WRITING_REQUEST_END", 1
    )[0]
    untrusted = prompt.user_prompt.split("UNTRUSTED_CONTEXT_START", 1)[1].split(
        "UNTRUSTED_CONTEXT_END", 1
    )[0]

    assert '"strategy_id": "technical_fit"' in authorized
    assert '"tone_profile": "concise_technical"' in authorized
    assert "P0_PUBLISHED_AGENT_CONFIGURATION_POLICY" in prompt.user_prompt
    assert "Published strategy: technical fit." in prompt.user_prompt
    assert "strategy_id" not in untrusted
    assert "ws_001" not in prompt.user_prompt
    assert "company_001" not in prompt.user_prompt
    assert "contact_001" not in prompt.user_prompt
    assert "cfg_2026_08_02_v1" not in prompt.user_prompt
    assert "mat_001" not in prompt.user_prompt
    assert prompt.metadata["strategy_id"] == "technical_fit"
    assert prompt.metadata["agent_config_version_id"] == "cfg_2026_08_02_v1"


def test_standalone_request_remains_backward_compatible() -> None:
    payload = integrated_payload()
    payload.pop("integration_context")
    materials = payload["reference_materials"]
    assert isinstance(materials, list)
    assert isinstance(materials[0], dict)
    materials[0].pop("material_id")

    request = OutreachRequest.model_validate(payload)
    prompt = build_prompt(request)

    assert request.integration_context is None
    assert "P0_SELECTED_STRATEGY_POLICY" not in prompt.user_prompt
    assert "strategy_id" not in prompt.metadata
    assert "agent_config_version_id" not in prompt.metadata
