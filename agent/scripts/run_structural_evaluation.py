"""Run the Stage-A frozen cases through the Stage-C service pipeline."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from outreach_agent.config import Settings
from outreach_agent.llm import FakeLLM, LLMClient
from outreach_agent.main import build_default_client
from outreach_agent.prompt_builder import PROMPT_VERSION
from outreach_agent.schemas import OutreachRequest
from outreach_agent.service import OutreachService

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CASES_PATH = REPOSITORY_ROOT / "evaluation" / "cases.json"
DEFAULT_OUTPUT = REPOSITORY_ROOT / "evaluation" / "runs" / "structural-results.json"


def adapt_frozen_case(
    case: dict[str, Any],
    *,
    include_profile_snapshot: bool = False,
) -> OutreachRequest:
    """Map a Stage-A case into Stage C, opting into R3.3-only snapshot evidence."""

    source = case["input"]
    contact = source["contact"]
    product = source["product"]
    target_company = source["target_company"]
    sender_company = source["sender_company"]
    events = source.get("interaction_history", {}).get("events", [])
    documents = source.get("uploaded_documents", [])

    payload: dict[str, Any] = {
        "channel": source["channel"],
        "stage": source["stage"],
        "language": source["output_language"],
        "sender": {
            "name": source["sender"].get("name"),
            "title": source["sender"].get("title"),
        },
        "sender_company": {
            "name": sender_company["name"],
            "description": sender_company.get("description"),
            "region": source.get("region"),
        },
        "product": {
            "name": product["name"],
            "description": product.get("description"),
            "proof_points": product.get("proof_points", []),
            "limitations": [
                point
                for point in product.get("proof_points", [])
                if any(marker in point.casefold() for marker in ("not ", "only", "limited", "no "))
            ],
        },
        "target_company": {
            "name": target_company["name"],
            "description": target_company.get("description"),
            "region": source.get("region"),
        },
        "contact": {
            "linkedin_url": contact.get("linkedin_url"),
            "name": contact.get("name"),
            "title": contact.get("title"),
            "headline": contact.get("headline"),
            "department": contact.get("department"),
            "seniority": contact.get("seniority"),
            "current_company": contact.get("company"),
            "region": source.get("region"),
            "bio": contact.get("bio"),
            "known_responsibilities": contact.get("known_responsibilities", []),
        },
        "interaction_history": [
            {
                "date": event.get("date"),
                "event_type": event.get("type", "interaction"),
                "note": event["note"],
            }
            for event in events
        ],
        "reference_materials": [
            {
                "source_name": document["filename"],
                "media_type": _media_type(document["filename"]),
                "content": document["text"],
            }
            for document in documents
        ],
        "user_instruction": source.get("user_instruction"),
    }
    if include_profile_snapshot:
        payload["contact"]["source"] = contact.get("source")
        payload["contact"]["profile_snapshot"] = (
            {
                "source": contact["profile_snapshot"].get("source"),
                "name": contact["profile_snapshot"].get("name"),
                "title": contact["profile_snapshot"].get("title"),
                "current_company": contact["profile_snapshot"].get("company"),
            }
            if contact.get("profile_snapshot")
            else None
        )
    return OutreachRequest.model_validate(payload)


def _media_type(filename: str) -> str:
    suffix = Path(filename).suffix.casefold()
    if suffix in {".md", ".markdown"}:
        return "text/markdown"
    return "text/plain"


async def run_evaluation(client: LLMClient) -> dict[str, Any]:
    """Execute all frozen cases and return a bounded, reviewable report."""

    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    service = OutreachService(client)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for case in frozen["cases"]:
        try:
            request = adapt_frozen_case(case)
            response = await service.generate(request)
            results.append(
                {
                    "id": case["id"],
                    "title": case["title"],
                    "coverage_tags": case["coverage_tags"],
                    "result": response.model_dump(mode="json"),
                }
            )
        except Exception as error:  # noqa: BLE001 - report every frozen-case failure
            errors.append(
                {
                    "id": case["id"],
                    "error_type": type(error).__name__,
                    "message": str(error),
                }
            )

    status_counts = Counter(item["result"]["send_readiness"]["status"] for item in results)
    suppressed_ids = [item["id"] for item in results if item["result"]["draft"]["suppressed"]]
    structural_checks = {
        "all_14_cases_completed": len(results) == 14 and not errors,
        "prompt_version_is_current": all(
            item["result"]["generation"]["prompt_version"] == PROMPT_VERSION for item in results
        ),
        "channel_subject_invariants_hold": all(
            _channel_subject_invariant(item["result"]) for item in results
        ),
        "material_mismatch_is_suppressed": "OD-EVAL-014" in suppressed_ids,
        "identity_conflict_is_exposed": any(
            item["id"] == "OD-EVAL-004" and item["result"]["conflicts"] for item in results
        ),
    }
    return {
        "run_type": "Stage-C structural regression",
        "quality_boundary": (
            "FakeLLM validates routing, schema, safety gates, and all 14 frozen inputs. "
            "It does not validate recipient-facing writing quality."
        ),
        "source_eval_set": str(CASES_PATH.relative_to(REPOSITORY_ROOT)),
        "source_eval_sha256": hashlib.sha256(CASES_PATH.read_bytes()).hexdigest(),
        "case_count": len(frozen["cases"]),
        "completed_count": len(results),
        "error_count": len(errors),
        "send_readiness_counts": dict(sorted(status_counts.items())),
        "suppressed_case_ids": suppressed_ids,
        "structural_checks": structural_checks,
        "errors": errors,
        "cases": results,
    }


def _channel_subject_invariant(result: dict[str, Any]) -> bool:
    draft = result["draft"]
    if draft["suppressed"]:
        return draft["subject"] is None
    if result["channel"] == "email":
        return bool(draft["subject"])
    return draft["subject"] is None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--provider",
        choices=("fake", "configured"),
        default="fake",
        help="Use deterministic FakeLLM or the provider configured in agent/.env.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client: LLMClient = (
        FakeLLM(model="fake-stage-c-v0.2")
        if args.provider == "fake"
        else build_default_client(Settings())
    )
    report = asyncio.run(run_evaluation(client))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))
    print(f"Saved: {args.output}")
    if report["error_count"] or not all(report["structural_checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
