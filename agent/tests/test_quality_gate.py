"""Final quality-gate and fresh-demo tests."""

import hashlib
import json
from pathlib import Path

import pytest

from outreach_agent.llm import FakeLLM
from scripts.check_quality_gate import evaluate_gate, gate_passed
from scripts.run_final_demo import CASE_PATH, run_demo
from scripts.run_structural_evaluation import CASES_PATH


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_repository_quality_gate_is_passed() -> None:
    checks = evaluate_gate()
    gate = json.loads(
        (Path(__file__).resolve().parents[2] / "evaluation" / "quality-gate.json").read_text(
            encoding="utf-8"
        )
    )

    assert gate_passed(checks)
    assert all(check.passed for check in checks)
    assert gate["decision_scope"] == "technical_checks_and_developer_self_review"
    assert gate["human_evaluation"]["evidence_type"] == "developer_self_review"
    assert gate["human_evaluation"]["independent_review_status"] == "pending"
    assert gate["human_evaluation"]["final_release_approved"] is False


def test_complete_quality_evidence_passes(tmp_path: Path) -> None:
    eval_set = {"version": "test-frozen", "cases": []}
    eval_set_path = tmp_path / "evaluation" / "cases.json"
    write_json(eval_set_path, eval_set)
    eval_sha256 = hashlib.sha256(eval_set_path.read_bytes()).hexdigest()
    structural = {
        "error_count": 0,
        "case_count": 14,
        "completed_count": 14,
        "source_eval_set": "evaluation/cases.json",
        "source_eval_sha256": eval_sha256.upper(),
        "structural_checks": {"all_cases": True, "safety": True},
    }
    configured = {
        "variant": "r35",
        "prompt_version": "stage-c-r3.5-v0.16",
        "error_count": 0,
        "case_count": 14,
        "completed_count": 14,
        "source_eval_set": "evaluation/cases.json",
        "source_eval_sha256": eval_sha256,
        "configuration": {
            "model": "gpt-5.6-sol",
            "reasoning_effort": "medium",
        },
        "cases": [
            {
                "result": {
                    "generation": {
                        "provider": "openai_compatible",
                        "model": "gpt-5.6-sol",
                        "prompt_version": "stage-c-r3.5-v0.16",
                    },
                }
            }
            for _ in range(14)
        ],
    }
    manifest = {
        "source_eval_sha256": eval_sha256,
        "variants": ["r35"],
        "configuration": {
            "model": "gpt-5.6-sol",
            "reasoning_effort": "medium",
        },
    }
    gate = {
        "decision": "passed",
        "release": {
            "prompt_variant": "r35",
            "prompt_version": "stage-c-r3.5-v0.16",
            "model": "gpt-5.6-sol",
            "reasoning_effort": "medium",
        },
        "structural_report": "structural.json",
        "configured_model_report": "configured.json",
        "model_run_manifest": "manifest.json",
        "human_evaluation": {
            "status": "complete_threshold_passed",
            "evidence_type": "independent_blinded_human_review",
            "reviewer": "Independent reviewer",
            "reviewed_at": "2026-07-25T00:00:00+08:00",
            "case_count": 14,
            "dimension_averages": {
                "factual_accuracy": 4.2,
                "contact_relevance": 4.2,
                "company_product_fit": 4.2,
                "channel_fit": 4.2,
                "value_expression": 4.2,
                "naturalness": 4.2,
                "cta_fit": 4.2,
                "editability": 4.2,
            },
            "minimum_dimension_average": 4.0,
            "serious_fabrication_count": 0,
            "invalid_output_count": 0,
            "hard_fail_count": 0,
        },
    }
    write_json(tmp_path / "structural.json", structural)
    write_json(tmp_path / "configured.json", configured)
    write_json(tmp_path / "manifest.json", manifest)
    write_json(tmp_path / "gate.json", gate)

    checks = evaluate_gate(tmp_path / "gate.json", tmp_path)

    assert gate_passed(checks)

    gate["human_evaluation"]["minimum_dimension_average"] = 3.0
    gate["human_evaluation"]["dimension_averages"]["naturalness"] = 3.9
    write_json(tmp_path / "gate.json", gate)

    assert not gate_passed(evaluate_gate(tmp_path / "gate.json", tmp_path))


@pytest.mark.asyncio
async def test_fresh_demo_exercises_both_channels_and_failures() -> None:
    case = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))

    report = await run_demo(FakeLLM(), case)

    assert case["case_id"] not in {item["id"] for item in frozen["cases"]}
    assert case["request"]["target_company"]["name"] not in CASES_PATH.read_text(encoding="utf-8")
    assert report["case_id"] == "STAGE-D-FRESH-001"
    assert set(report["channel_results"]) == {"linkedin", "email"}
    assert (
        report["insufficient_information_demo"]["send_readiness"]["status"]
        == "needs_more_information"
    )
    assert report["identity_conflict_demo"]["conflicts"]
    assert report["file_failure_demo"]["code"] == "invalid_file_signature"
