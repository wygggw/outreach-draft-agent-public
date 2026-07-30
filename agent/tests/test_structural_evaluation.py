"""Frozen-evaluation adapter coverage for Stage C."""

import json

from scripts.run_structural_evaluation import CASES_PATH, adapt_frozen_case


def test_all_frozen_stage_a_cases_map_to_stage_c_contract() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))

    requests = [adapt_frozen_case(case) for case in frozen["cases"]]

    assert len(requests) == 14
    assert {request.channel.value for request in requests} == {"linkedin", "email"}
    assert {request.stage.value for request in requests} == {
        "first_touch",
        "follow_up",
        "re_engagement",
    }
    assert requests[10].contact.name == "Rafael Costa"
    assert requests[13].product.limitations


def test_conflicting_profile_snapshot_is_preserved_for_deterministic_analysis() -> None:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    case = next(item for item in frozen["cases"] if item["id"] == "OD-EVAL-004")

    request = adapt_frozen_case(case, include_profile_snapshot=True)

    assert request.contact.source == "synthetic_internal_database"
    assert request.contact.title == "Supply Chain Manager"
    assert request.contact.current_company == "Vela Therapeutics"
    assert request.contact.profile_snapshot is not None
    assert request.contact.profile_snapshot.source == (
        "synthetic_compliant_profile_snapshot"
    )
    assert request.contact.profile_snapshot.title == "Director of Procurement"
    assert request.contact.profile_snapshot.current_company == "Aurelia Biologics"
