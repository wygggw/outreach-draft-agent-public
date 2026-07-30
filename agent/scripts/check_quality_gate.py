"""Fail closed unless the current candidate has complete recorded quality evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GATE_PATH = REPOSITORY_ROOT / "evaluation" / "quality-gate.json"
REQUIRED_DIMENSIONS = (
    "factual_accuracy",
    "contact_relevance",
    "company_product_fit",
    "channel_fit",
    "value_expression",
    "naturalness",
    "cta_fit",
    "editability",
)
EXPECTED_EVAL_SET = "evaluation/cases.json"
LEGACY_EVAL_SET = "stage-a/versions/v0.1/evals/cases.json"
EXPECTED_VARIANT = "r35"
EXPECTED_PROMPT_VERSION = "stage-c-r3.5-v0.16"
EXPECTED_MODEL = "gpt-5.6-sol"
EXPECTED_REASONING_EFFORT = "medium"


@dataclass(frozen=True)
class GateCheck:
    """One machine-readable release prerequisite."""

    name: str
    passed: bool
    detail: str


def evaluate_gate(
    gate_path: Path = DEFAULT_GATE_PATH,
    repository_root: Path = REPOSITORY_ROOT,
) -> list[GateCheck]:
    """Validate structural, configured-model, and recorded human-review evidence."""

    try:
        gate = _read_json(gate_path)
    except (OSError, TypeError, ValueError) as error:
        return [GateCheck("gate_file", False, f"Cannot read quality gate: {error}")]

    checks = [
        GateCheck(
            "decision",
            gate.get("decision") == "passed",
            f"decision={gate.get('decision', 'missing')}",
        )
    ]
    eval_set_path = repository_root / EXPECTED_EVAL_SET
    try:
        expected_eval_sha256 = hashlib.sha256(eval_set_path.read_bytes()).hexdigest()
    except OSError:
        expected_eval_sha256 = None

    structural_path = _resolve_evidence_path(
        gate.get("structural_report"),
        repository_root,
    )
    structural = _read_optional_json(structural_path)
    structural_passed = bool(
        structural
        and structural.get("error_count") == 0
        and structural.get("case_count") == 14
        and structural.get("completed_count") == 14
        and str(structural.get("source_eval_set", "")).replace("\\", "/")
        in {EXPECTED_EVAL_SET, LEGACY_EVAL_SET}
        and expected_eval_sha256 is not None
        and str(structural.get("source_eval_sha256", "")).lower()
        == expected_eval_sha256.lower()
        and structural.get("structural_checks")
        and all(structural["structural_checks"].values())
    )
    checks.append(
        GateCheck(
            "structural_regression",
            structural_passed,
            str(structural_path) if structural_path else "missing structural_report",
        )
    )

    configured_path = _resolve_evidence_path(
        gate.get("configured_model_report"),
        repository_root,
    )
    configured = _read_optional_json(configured_path)
    configured_cases = configured.get("cases", []) if configured else []
    configured_passed = bool(
        configured
        and configured.get("error_count") == 0
        and configured.get("case_count") == 14
        and configured.get("completed_count") == 14
        and str(configured.get("source_eval_set", "")).replace("\\", "/")
        in {EXPECTED_EVAL_SET, LEGACY_EVAL_SET}
        and expected_eval_sha256 is not None
        and str(configured.get("source_eval_sha256", "")).lower()
        == expected_eval_sha256.lower()
        and len(configured_cases) == 14
        and all(
            item.get("result", {}).get("generation", {}).get("provider") not in {None, "fake"}
            for item in configured_cases
        )
    )
    checks.append(
        GateCheck(
            "configured_model_run",
            configured_passed,
            str(configured_path) if configured_path else "missing configured_model_report",
        )
    )

    manifest_path = _resolve_evidence_path(
        gate.get("model_run_manifest"),
        repository_root,
    )
    manifest = _read_optional_json(manifest_path)
    release = gate.get("release")
    if not isinstance(release, dict):
        release = {}
    configured_configuration = configured.get("configuration", {}) if configured else {}
    if not isinstance(configured_configuration, dict):
        configured_configuration = {}
    manifest_configuration = manifest.get("configuration", {}) if manifest else {}
    if not isinstance(manifest_configuration, dict):
        manifest_configuration = {}
    release_configuration_passed = bool(
        configured
        and manifest
        and release.get("prompt_variant") == EXPECTED_VARIANT
        and release.get("prompt_version") == EXPECTED_PROMPT_VERSION
        and release.get("model") == EXPECTED_MODEL
        and release.get("reasoning_effort") == EXPECTED_REASONING_EFFORT
        and configured.get("variant") == EXPECTED_VARIANT
        and configured.get("prompt_version") == EXPECTED_PROMPT_VERSION
        and configured_configuration.get("model") == EXPECTED_MODEL
        and configured_configuration.get("reasoning_effort") == EXPECTED_REASONING_EFFORT
        and manifest.get("variants") == [EXPECTED_VARIANT]
        and manifest_configuration.get("model") == EXPECTED_MODEL
        and manifest_configuration.get("reasoning_effort") == EXPECTED_REASONING_EFFORT
        and expected_eval_sha256 is not None
        and str(manifest.get("source_eval_sha256", "")).lower()
        == expected_eval_sha256.lower()
        and all(
            item.get("result", {}).get("generation", {}).get("model") == EXPECTED_MODEL
            and item.get("result", {}).get("generation", {}).get("prompt_version")
            == EXPECTED_PROMPT_VERSION
            for item in configured_cases
        )
    )
    checks.append(
        GateCheck(
            "release_configuration",
            release_configuration_passed,
            (
                f"variant={release.get('prompt_variant')}, "
                f"prompt={release.get('prompt_version')}, "
                f"model={release.get('model')}, "
                f"reasoning={release.get('reasoning_effort')}"
            ),
        )
    )

    human = gate.get("human_evaluation")
    if not isinstance(human, dict):
        human = {}
    configured_threshold = _number(
        human.get("minimum_dimension_average"),
        default=4.0,
    )
    threshold = max(configured_threshold or 4.0, 4.0)
    dimension_averages = human.get("dimension_averages")
    if not isinstance(dimension_averages, dict):
        dimension_averages = {}
    scored_dimensions = {
        name: _number(dimension_averages.get(name)) for name in REQUIRED_DIMENSIONS
    }
    dimensions_passed = bool(
        threshold is not None
        and all(
            score is not None and threshold <= score <= 5.0 for score in scored_dimensions.values()
        )
    )
    serious_fabrications = _integer(human.get("serious_fabrication_count"))
    case_count = _integer(human.get("case_count"))
    invalid_count = _integer(human.get("invalid_output_count"))
    hard_fail_count = _integer(human.get("hard_fail_count"))
    evidence_type = human.get("evidence_type")
    review_status = human.get("status")
    independent_review_status = human.get("independent_review_status")
    final_release_approved = human.get("final_release_approved")
    review_metadata_valid = bool(
        (
            evidence_type == "developer_self_review"
            and review_status == "developer_self_review_complete_threshold_met"
            and independent_review_status == "pending"
            and final_release_approved is False
        )
        or (
            evidence_type == "independent_blinded_human_review"
            and review_status == "complete_threshold_passed"
        )
    )
    human_passed = bool(
        dimensions_passed
        and serious_fabrications == 0
        and invalid_count == 0
        and hard_fail_count == 0
        and case_count == 14
        and review_metadata_valid
        and human.get("reviewer")
        and human.get("reviewed_at")
    )
    checks.append(
        GateCheck(
            "human_quality_review",
            human_passed,
            (
                f"dimensions={scored_dimensions}, threshold={threshold}, "
                f"serious_fabrications={serious_fabrications}, "
                f"invalid_outputs={invalid_count}, hard_fails={hard_fail_count}, "
                f"cases={case_count}, evidence_type={evidence_type}, "
                f"independent_review={independent_review_status}, "
                f"final_release_approved={final_release_approved}"
            ),
        )
    )

    return checks


def gate_passed(checks: list[GateCheck]) -> bool:
    return bool(checks) and all(check.passed for check in checks)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("expected a JSON object")
    return value


def _read_optional_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        return _read_json(path)
    except (OSError, TypeError, ValueError):
        return None


def _resolve_evidence_path(value: object, repository_root: Path) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value)
    return path if path.is_absolute() else repository_root / path


def _number(value: object, default: float | None = None) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


def _integer(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", type=Path, default=DEFAULT_GATE_PATH)
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checks = evaluate_gate(args.gate)
    if args.as_json:
        print(
            json.dumps(
                {
                    "passed": gate_passed(checks),
                    "checks": [asdict(check) for check in checks],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for check in checks:
            marker = "PASS" if check.passed else "BLOCK"
            print(f"[{marker}] {check.name}: {check.detail}")
    if not gate_passed(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
