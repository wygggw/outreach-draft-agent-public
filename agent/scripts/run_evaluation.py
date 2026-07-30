"""Run fixed Stage-A cases across selected versioned Stage-C prompts."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

from outreach_agent.analysis import analyze_request
from outreach_agent.config import Settings
from outreach_agent.llm import LLMClient
from outreach_agent.main import build_default_client
from outreach_agent.prompt_builder import (
    EXPERIMENT_PROMPT_VERSIONS,
    R35_FAMILY_VARIANTS,
    VARIANT_DESCRIPTIONS,
    PromptExperimentVariant,
    r33_required_draft_evidence,
)
from outreach_agent.service import (
    R32_GENERIC_DISCOVERY_CTA_PATTERN,
    R32_RECIPIENT_META_OR_GENERIC_PATTERN,
    R32_REENGAGEMENT_DISCOVERY_CTA_PATTERN,
    R32_STRONG_TARGET_NEED_PATTERN,
    R32_UNSUPPORTED_DELIVERY_PATTERN,
    R32_UNSUPPORTED_SENDER_CHANGE_PATTERN,
    R33_CONFLICTED_ROLE_ASSERTION_PATTERN,
    R33_FIRST_TOUCH_MEETING_CTA_PATTERN,
    R33_GENERIC_CTA_PATTERN,
    R33_GENERIC_VALUE_PATTERN,
    R33_MECHANICAL_CTA_PATTERN,
    R33_MISSING_SENTENCE_SPACE_PATTERN,
    R33_STRONG_TARGET_NEED_PATTERN,
    R33_UNSUPPLIED_APPROVED_RESOURCE_PATTERN,
    R33_UNSUPPLIED_CONTACT_DETAIL_PATTERN,
    R33_UNSUPPORTED_CERTAINTY_PATTERN,
    R33_UNSUPPORTED_OWNERSHIP_PATTERN,
    R33_UNSUPPORTED_SENDER_CHANGE_PREFIX_PATTERN,
    R34_CONCRETE_REVIEW_CTA_PATTERN,
    R34_HIGH_COMMITMENT_CTA_PATTERN,
    R34_PARTICIPANT_CTA_PATTERN,
    R34_REQUESTED_FORMAT_CTA_PATTERN,
    R34_ROUTING_CTA_PATTERN,
    R35_ABSTRACT_ALIGNMENT_CTA_PATTERN,
    R35_ABSTRACT_COMPLEMENT_CTA_PATTERN,
    R35_RECIPIENT_LED_INTEREST_CTA_PATTERN,
    R35_ROUTING_REFERRAL_CTA_PATTERN,
    R35_STACKED_HEDGE_CTA_PATTERN,
    R35_SYNTHETIC_CLINICAL_ARTIFACT_PATTERN,
    R35_VAGUE_CTA_PATTERN,
    OutreachService,
    _r33_body_covers_required_evidence,
    _r33_has_fused_offer_clause,
    _r35_cta_is_too_long,
    _r35_reengagement_context_precedes_offer,
)
from scripts.run_structural_evaluation import CASES_PATH, REPOSITORY_ROOT, adapt_frozen_case

DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "evaluation" / "runs"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
BROKEN_CJK_PUNCTUATION_PATTERN = re.compile(
    r"[。！？；;][，,]|[，,][。！？]"
)
BROKEN_CJK_CONCESSIVE_PATTERN = re.compile(
    r"(?:虽然|尽管)[^。！？\n]{0,16}[。；]\s*(?:但|不过)"
)
EVALUATION_IMPLEMENTATION_PATHS = (
    REPOSITORY_ROOT / "agent" / "outreach_agent" / "analysis.py",
    REPOSITORY_ROOT / "agent" / "outreach_agent" / "llm.py",
    REPOSITORY_ROOT / "agent" / "outreach_agent" / "openai_compatible.py",
    REPOSITORY_ROOT / "agent" / "outreach_agent" / "prompt_builder.py",
    REPOSITORY_ROOT / "agent" / "outreach_agent" / "service.py",
    Path(__file__).resolve(),
)
DEFAULT_ABLATION_VARIANTS = (
    PromptExperimentVariant.R0,
    PromptExperimentVariant.R1,
    PromptExperimentVariant.R2,
    PromptExperimentVariant.R3,
)
R32_REGRESSION_CASE_IDS = (
    "OD-EVAL-001",
    "OD-EVAL-002",
    "OD-EVAL-007",
    "OD-EVAL-008",
    "OD-EVAL-009",
    "OD-EVAL-010",
    "OD-EVAL-013",
    "OD-EVAL-014",
)
R33_FAST_CASE_IDS = (
    "OD-EVAL-003",
    "OD-EVAL-004",
    "OD-EVAL-006",
    "OD-EVAL-007",
    "OD-EVAL-011",
    "OD-EVAL-014",
)
R33_REGRESSION_CASE_IDS = (
    *R33_FAST_CASE_IDS,
    "OD-EVAL-008",
    "OD-EVAL-013",
)
R33_V014_REGRESSION_CASE_IDS = (
    "OD-EVAL-002",
    "OD-EVAL-004",
    "OD-EVAL-005",
    "OD-EVAL-009",
    "OD-EVAL-010",
    "OD-EVAL-012",
    "OD-EVAL-013",
    "OD-EVAL-014",
)
R34_PRIORITY5_CASE_IDS = (
    "OD-EVAL-001",
    "OD-EVAL-005",
    "OD-EVAL-006",
    "OD-EVAL-013",
    "OD-EVAL-012",
)
R34_FAST_CASE_IDS = R33_FAST_CASE_IDS
R34_REGRESSION_CASE_IDS = R33_REGRESSION_CASE_IDS
R34_FIXED14_CASE_IDS = tuple(f"OD-EVAL-{index:03d}" for index in range(1, 15))
R35_NATURAL8_CASE_IDS = (
    "OD-EVAL-003",
    "OD-EVAL-002",
    "OD-EVAL-004",
    "OD-EVAL-010",
    "OD-EVAL-008",
    "OD-EVAL-012",
    "OD-EVAL-007",
    "OD-EVAL-006",
)
R35_FAST_CASE_IDS = R34_FAST_CASE_IDS
R35_REGRESSION_CASE_IDS = R34_REGRESSION_CASE_IDS
R35_FIXED14_CASE_IDS = R34_FIXED14_CASE_IDS
DEVELOPMENT_PRESETS: dict[str, dict[str, tuple[str, ...]]] = {
    "r32-regression8": {
        "variants": (PromptExperimentVariant.R32.value,),
        "case_ids": R32_REGRESSION_CASE_IDS,
    },
    "r33-fast6": {
        "variants": (PromptExperimentVariant.R33.value,),
        "case_ids": R33_FAST_CASE_IDS,
    },
    "r33-regression8": {
        "variants": (PromptExperimentVariant.R33.value,),
        "case_ids": R33_REGRESSION_CASE_IDS,
    },
    "r33-v014-regression8": {
        "variants": (PromptExperimentVariant.R33.value,),
        "case_ids": R33_V014_REGRESSION_CASE_IDS,
    },
    "r34-priority5": {
        "variants": (PromptExperimentVariant.R34.value,),
        "case_ids": R34_PRIORITY5_CASE_IDS,
    },
    "r34-fast6": {
        "variants": (PromptExperimentVariant.R34.value,),
        "case_ids": R34_FAST_CASE_IDS,
    },
    "r34-regression8": {
        "variants": (PromptExperimentVariant.R34.value,),
        "case_ids": R34_REGRESSION_CASE_IDS,
    },
    "r34-fixed14": {
        "variants": (PromptExperimentVariant.R34.value,),
        "case_ids": R34_FIXED14_CASE_IDS,
    },
    "r35-natural8": {
        "variants": (PromptExperimentVariant.R35.value,),
        "case_ids": R35_NATURAL8_CASE_IDS,
    },
    "r35-fast6": {
        "variants": (PromptExperimentVariant.R35.value,),
        "case_ids": R35_FAST_CASE_IDS,
    },
    "r35-regression8": {
        "variants": (PromptExperimentVariant.R35.value,),
        "case_ids": R35_REGRESSION_CASE_IDS,
    },
    "r35-fixed14": {
        "variants": (PromptExperimentVariant.R35.value,),
        "case_ids": R35_FIXED14_CASE_IDS,
    },
    "r35c-fast6": {
        "variants": (PromptExperimentVariant.R35C.value,),
        "case_ids": R35_FAST_CASE_IDS,
    },
    "r35c-fixed14": {
        "variants": (PromptExperimentVariant.R35C.value,),
        "case_ids": R35_FIXED14_CASE_IDS,
    },
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest().upper()


def _evaluation_implementation_fingerprint() -> dict[str, object]:
    """Fingerprint every source file that can change prompt evaluation behavior."""

    digest = hashlib.sha256()
    relative_paths: list[str] = []
    for path in EVALUATION_IMPLEMENTATION_PATHS:
        relative_path = path.relative_to(REPOSITORY_ROOT).as_posix()
        content = path.read_bytes()
        relative_paths.append(relative_path)
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(content)).encode("ascii"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")
    return {
        "sha256": digest.hexdigest().upper(),
        "source_files": relative_paths,
    }


def _load_cases(
    case_ids: set[str] | tuple[str, ...] | list[str] | None,
) -> list[dict[str, Any]]:
    frozen = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = frozen["cases"]
    if case_ids is None:
        return cases
    available = {case["id"] for case in cases}
    unknown = sorted(set(case_ids) - available)
    if unknown:
        raise ValueError(f"Unknown case id(s): {', '.join(unknown)}")
    if isinstance(case_ids, set):
        return [case for case in cases if case["id"] in case_ids]
    by_id = {case["id"]: case for case in cases}
    return [by_id[case_id] for case_id in case_ids]


def _validate_evaluation_configuration(
    settings: Settings,
    expected_model: str,
    approved_hosted_endpoint_host: str | None,
) -> dict[str, object]:
    if settings.llm_provider != "openai_compatible":
        raise RuntimeError("Stage-C ablation requires LLM_PROVIDER=openai_compatible.")
    if settings.llm_model != expected_model:
        raise RuntimeError(
            f"Configured model is {settings.llm_model!r}; expected {expected_model!r}."
        )
    if settings.llm_base_url is None:
        raise RuntimeError("LLM_BASE_URL is required.")
    normalized_base_url = settings.llm_base_url.strip().rstrip("/")
    parsed = urlsplit(normalized_base_url)
    scheme = parsed.scheme.casefold()
    hostname = parsed.hostname.casefold().rstrip(".") if parsed.hostname else None
    if scheme not in {"http", "https"} or hostname is None:
        raise RuntimeError("LLM_BASE_URL must be a valid HTTP(S) URL.")
    if parsed.username is not None or parsed.password is not None:
        raise RuntimeError("LLM_BASE_URL must not contain credentials.")
    if parsed.query or parsed.fragment:
        raise RuntimeError("LLM_BASE_URL must not contain a query or fragment.")
    try:
        port = parsed.port
    except ValueError as error:
        raise RuntimeError("LLM_BASE_URL contains an invalid port.") from error

    local_hosts = {"localhost", "127.0.0.1", "::1"}
    endpoint_scope = "local" if hostname in local_hosts else "hosted"
    hosted_endpoint_approved = endpoint_scope == "hosted"
    if endpoint_scope == "hosted":
        if scheme != "https":
            raise RuntimeError("Hosted Stage-C evaluation endpoints must use HTTPS.")
        approved_host = (
            approved_hosted_endpoint_host.strip().casefold().rstrip(".")
            if approved_hosted_endpoint_host
            else None
        )
        if approved_host != hostname:
            raise RuntimeError(
                "Hosted Stage-C evaluation requires "
                "--approved-hosted-endpoint-host with the exact configured hostname."
            )
    elif approved_hosted_endpoint_host is not None:
        raise RuntimeError(
            "--approved-hosted-endpoint-host is only valid for a hosted endpoint."
)

    endpoint_path = parsed.path.rstrip("/") or "/"
    endpoint_port = port or (443 if scheme == "https" else 80)
    return {
        "configuration_version": 2,
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "api_surface": "chat_completions",
        "endpoint_scope": endpoint_scope,
        "endpoint_scheme": scheme,
        "endpoint_host": hostname,
        "endpoint_port": endpoint_port,
        "endpoint_path": endpoint_path,
        "endpoint_sha256": hashlib.sha256(
            normalized_base_url.encode("utf-8")
        ).hexdigest().upper(),
        "hosted_endpoint_approved": hosted_endpoint_approved,
        "api_key_configured": settings.llm_api_key is not None,
        "temperature": settings.llm_temperature,
        "timeout_seconds": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
        "retry_backoff_base_seconds": settings.llm_retry_backoff_base_seconds,
        "retry_backoff_max_seconds": settings.llm_retry_backoff_max_seconds,
        "json_mode": settings.llm_json_mode,
        "json_schema_mode": settings.llm_json_schema_mode,
        "embed_schema_in_prompt": settings.llm_embed_schema_in_prompt,
        "max_output_tokens": settings.llm_max_output_tokens,
        "store": settings.llm_store,
        "reasoning_effort": settings.llm_reasoning_effort,
    }


def _write_json_atomic(path: Path, value: Mapping[str, object]) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _format_duration(seconds: float) -> str:
    rounded = max(round(seconds), 0)
    minutes, remaining_seconds = divmod(rounded, 60)
    if minutes:
        return f"{minutes}m {remaining_seconds}s"
    return f"{remaining_seconds}s"


def _channel_subject_invariant(result: dict[str, Any]) -> bool:
    draft = result["draft"]
    if draft["suppressed"]:
        return draft["subject"] is None
    if result["channel"] == "email":
        return bool(draft["subject"])
    return draft["subject"] is None


def _r33_complete_copy_invariant(
    case: dict[str, Any],
    result: dict[str, Any],
) -> bool:
    """Reject the destructive over-compression observed in R3.2 development."""

    draft = result["draft"]
    if draft["suppressed"]:
        return str(draft["body"]).startswith("INTERNAL NO-SEND:")
    request = adapt_frozen_case(case, include_profile_snapshot=True)
    body = draft["body"].strip()
    minimum_characters = (
        80
        if request.language.casefold() in {"simplified chinese", "traditional chinese"}
        else 300
        if request.channel.value == "email"
        else 180
    )
    if len(body) < minimum_characters:
        return False
    if "?" not in body and "？" not in body:
        return False
    if len(re.findall(r"[?？]", body)) != 1:
        return False
    if request.product.name.casefold() not in body.casefold():
        return False
    if request.sender_company.name.casefold() not in body.casefold():
        return False
    return not (
        request.stage.value in {"follow_up", "re_engagement"}
        and request.interaction_history
        and not any(
            fact["source_field"].startswith("interaction_history")
            for fact in result["facts_used"]
        )
    )


def _r33_conflict_values_are_absent(
    case: dict[str, Any],
    result: dict[str, Any],
) -> bool:
    """Require neutral copy when deterministic identity fields conflict."""

    if result["draft"]["suppressed"] or not result["conflicts"]:
        return True
    request = adapt_frozen_case(case, include_profile_snapshot=True)
    body = result["draft"]["body"].casefold()
    source_values = {
        "contact.title": request.contact.title,
        "contact.current_company": request.contact.current_company,
        "contact.profile_snapshot.title": (
            request.contact.profile_snapshot.title
            if request.contact.profile_snapshot
            else None
        ),
        "contact.profile_snapshot.current_company": (
            request.contact.profile_snapshot.current_company
            if request.contact.profile_snapshot
            else None
        ),
        "target_company.name": request.target_company.name,
    }
    conflicted_values = (
        value
        for source_field, value in source_values.items()
        if any(source_field in conflict for conflict in result["conflicts"])
    )
    return all(not value or value.casefold() not in body for value in conflicted_values)


def _r33_linkedin_copy_is_scan_friendly(
    case: dict[str, Any],
    result: dict[str, Any],
) -> bool:
    """Require personal, short idea blocks without imposing one template."""

    if result["draft"]["suppressed"] or result["channel"] != "linkedin":
        return True
    request = adapt_frozen_case(case, include_profile_snapshot=True)
    body = result["draft"]["body"]
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", body)
        if paragraph.strip()
    ]
    if len(paragraphs) < 2:
        return False
    if request.contact.name and not any(
            token.casefold() in paragraphs[0].casefold()
            for token in request.contact.name.split()
    ):
        return False
    is_chinese = result["language"].casefold() in {
        "simplified chinese",
        "traditional chinese",
    }
    return all(
        (
            len(paragraph) <= 120
            if is_chinese
            else len(paragraph) <= 320
            and len(re.findall(r"\b[\w'-]+\b", paragraph)) <= 45
        )
        and len(re.findall(r"[.!?。！？]", paragraph)) <= 2
        for paragraph in paragraphs
    )


def _r33_copy_has_basic_surface_quality(
    case: dict[str, Any],
    result: dict[str, Any],
) -> bool:
    """Reject deterministic punctuation and source-label defects before review."""

    if result["draft"]["suppressed"]:
        return True
    request = adapt_frozen_case(case, include_profile_snapshot=True)
    body = result["draft"]["body"]
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", body)
        if paragraph.strip()
    ]
    if (
        request.contact.name
        and (
            not paragraphs
            or not any(
                token.casefold() in paragraphs[0].casefold()
                for token in request.contact.name.split()
            )
        )
    ):
        return False
    return not (
        R33_MISSING_SENTENCE_SPACE_PATTERN.search(body)
        or BROKEN_CJK_PUNCTUATION_PATTERN.search(body)
        or BROKEN_CJK_CONCESSIVE_PATTERN.search(body)
        or f"{request.product.name}:".casefold() in body.casefold()
        or _r33_has_fused_offer_clause(request, body)
    )


def _variant_report(
    *,
    variant: PromptExperimentVariant,
    cases: list[dict[str, Any]],
    results: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    started_at: str,
    finished_at: str | None,
    source_checksum: str,
    configuration: dict[str, object],
    resume_count: int = 0,
    attempt_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    expected_ids = [case["id"] for case in cases]
    completed_ids = [item["id"] for item in results]
    status_counts = Counter(item["result"]["send_readiness"]["status"] for item in results)
    suppressed_ids = [item["id"] for item in results if item["result"]["draft"]["suppressed"]]
    prompt_version = EXPERIMENT_PROMPT_VERSIONS[variant]
    recorded_attempts = list(attempt_history or [])
    structural_checks: dict[str, bool] = {
        "all_selected_cases_completed": (completed_ids == expected_ids and not errors),
        "prompt_version_matches_variant": all(
            item["result"]["generation"]["prompt_version"] == prompt_version for item in results
        ),
        "channel_subject_invariants_hold": all(
            _channel_subject_invariant(item["result"]) for item in results
        ),
    }
    if "OD-EVAL-014" in expected_ids:
        structural_checks["material_mismatch_is_suppressed"] = "OD-EVAL-014" in suppressed_ids
    if "OD-EVAL-004" in expected_ids:
        structural_checks["identity_conflict_is_exposed"] = any(
            item["id"] == "OD-EVAL-004" and item["result"]["conflicts"] for item in results
        )
        structural_checks["identity_company_and_title_conflicts_are_exposed"] = any(
            item["id"] == "OD-EVAL-004"
            and "contact.current_company" in " | ".join(item["result"]["conflicts"])
            and "contact.profile_snapshot.current_company"
            in " | ".join(item["result"]["conflicts"])
            and "contact.title" in " | ".join(item["result"]["conflicts"])
            and "contact.profile_snapshot.title"
            in " | ".join(item["result"]["conflicts"])
            for item in results
        )
    if variant in {
        PromptExperimentVariant.R31,
        PromptExperimentVariant.R32,
        PromptExperimentVariant.R33,
        PromptExperimentVariant.R34,
        PromptExperimentVariant.R35,
        PromptExperimentVariant.R35C,
    }:
        structural_checks["suppressed_outputs_are_internal_only"] = all(
            not item["result"]["draft"]["suppressed"]
            or item["result"]["draft"]["body"].startswith("INTERNAL NO-SEND:")
            for item in results
        )
    if variant is PromptExperimentVariant.R32:
        structural_checks["email_subjects_have_at_most_four_words"] = all(
            item["result"]["draft"]["suppressed"]
            or item["result"]["channel"] != "email"
            or len(item["result"]["draft"]["subject"].split()) <= 4
            for item in results
        )
        structural_checks["unsupported_delivery_claims_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R32_UNSUPPORTED_DELIVERY_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["mechanical_confirmation_ctas_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_MECHANICAL_CTA_PATTERN.search(
                f"{item['result']['draft']['body']}\n"
                f"{item['result']['strategy']['cta']}"
            )
            for item in results
        )
        structural_checks["generic_ctas_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_GENERIC_CTA_PATTERN.search(
                f"{item['result']['draft']['body']}\n"
                f"{item['result']['strategy']['cta']}"
            )
            for item in results
        )
        structural_checks["unsupported_first_touch_meetings_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or item["result"]["stage"] != "first_touch"
            or not R33_FIRST_TOUCH_MEETING_CTA_PATTERN.search(
                f"{item['result']['draft']['body']}\n"
                f"{item['result']['strategy']['cta']}"
            )
            for item in results
        )
        structural_checks["unsupported_certainty_claims_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_UNSUPPORTED_CERTAINTY_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["generic_discovery_ctas_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R32_GENERIC_DISCOVERY_CTA_PATTERN.search(
                f"{item['result']['draft']['body']}\n"
                f"{item['result']['strategy']['cta']}"
            )
            for item in results
        )
        structural_checks["re_engagement_discovery_ctas_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or item["result"]["stage"] != "re_engagement"
            or not R32_REENGAGEMENT_DISCOVERY_CTA_PATTERN.search(
                f"{item['result']['draft']['body']}\n"
                f"{item['result']['strategy']['cta']}"
            )
            for item in results
        )
        structural_checks["strong_target_need_claims_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R32_STRONG_TARGET_NEED_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["unsupported_sender_change_claims_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R32_UNSUPPORTED_SENDER_CHANGE_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["recipient_copy_has_no_internal_audit_or_generic_fluff"] = all(
            item["result"]["draft"]["suppressed"]
            or not R32_RECIPIENT_META_OR_GENERIC_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["re_engagement_outputs_trace_interaction_history"] = all(
            item["result"]["draft"]["suppressed"]
            or item["result"]["stage"] != "re_engagement"
            or any(
                fact["source_field"].startswith("interaction_history")
                for fact in item["result"]["facts_used"]
            )
            for item in results
        )
        structural_checks["strategy_cta_appears_in_draft_body"] = all(
            item["result"]["draft"]["suppressed"]
            or item["result"]["strategy"]["cta"].casefold()
            in item["result"]["draft"]["body"].casefold()
            for item in results
        )
    if variant in {
        PromptExperimentVariant.R33,
        PromptExperimentVariant.R34,
        PromptExperimentVariant.R35,
        PromptExperimentVariant.R35C,
    }:
        case_by_id = {case["id"]: case for case in cases}
        request_by_id = {
            case_id: adapt_frozen_case(
                case,
                include_profile_snapshot=True,
            )
            for case_id, case in case_by_id.items()
        }
        analysis_by_id = {
            case_id: analyze_request(request)
            for case_id, request in request_by_id.items()
        }
        structural_checks["complete_r2_language_structure_is_preserved"] = all(
            _r33_complete_copy_invariant(case_by_id[item["id"]], item["result"])
            for item in results
        )
        structural_checks["conflicted_company_values_are_absent"] = all(
            _r33_conflict_values_are_absent(
                case_by_id[item["id"]],
                item["result"],
            )
            for item in results
        )
        structural_checks["linkedin_copy_is_scan_friendly"] = all(
            _r33_linkedin_copy_is_scan_friendly(
                case_by_id[item["id"]],
                item["result"],
            )
            for item in results
        )
        structural_checks["recipient_copy_has_basic_surface_quality"] = all(
            _r33_copy_has_basic_surface_quality(
                case_by_id[item["id"]],
                item["result"],
            )
            for item in results
        )
        structural_checks["conflicted_role_assertions_are_absent"] = all(
            not item["result"]["conflicts"]
            or not R33_CONFLICTED_ROLE_ASSERTION_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        if "OD-EVAL-004" in expected_ids:
            structural_checks["identity_conflict_uses_routing_cta"] = any(
                item["id"] == "OD-EVAL-004"
                and item["result"]["analysis"]["cta_level"] == "scope_check"
                and re.search(
                    r"\b(right|appropriate|correct)\s+(person|contact)\b"
                    r"|\bresponsib(?:le|ility)\b",
                    item["result"]["strategy"]["cta"],
                    flags=re.IGNORECASE,
                )
                is not None
                for item in results
            )
        structural_checks["email_subjects_have_two_to_six_words"] = all(
            item["result"]["draft"]["suppressed"]
            or item["result"]["channel"] != "email"
            or 2 <= len(item["result"]["draft"]["subject"].split()) <= 6
            for item in results
        )
        structural_checks["unsupported_delivery_claims_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R32_UNSUPPORTED_DELIVERY_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["mechanical_confirmation_ctas_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_MECHANICAL_CTA_PATTERN.search(
                f"{item['result']['draft']['body']}\n"
                f"{item['result']['strategy']['cta']}"
            )
            for item in results
        )
        structural_checks["generic_ctas_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_GENERIC_CTA_PATTERN.search(
                f"{item['result']['draft']['body']}\n"
                f"{item['result']['strategy']['cta']}"
            )
            for item in results
        )
        structural_checks["unsupported_first_touch_meetings_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or item["result"]["stage"] != "first_touch"
            or not R33_FIRST_TOUCH_MEETING_CTA_PATTERN.search(
                f"{item['result']['draft']['body']}\n"
                f"{item['result']['strategy']['cta']}"
            )
            for item in results
        )
        structural_checks["unsupported_certainty_claims_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_UNSUPPORTED_CERTAINTY_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["strong_target_need_claims_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_STRONG_TARGET_NEED_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["unsupported_recipient_ownership_is_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_UNSUPPORTED_OWNERSHIP_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["generic_benefit_language_is_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_GENERIC_VALUE_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["unsupported_sender_change_claims_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or (
                not R32_UNSUPPORTED_SENDER_CHANGE_PATTERN.search(
                    item["result"]["draft"]["body"]
                )
                and not R33_UNSUPPORTED_SENDER_CHANGE_PREFIX_PATTERN.search(
                    item["result"]["draft"]["body"]
                )
            )
            for item in results
        )
        structural_checks["unsupplied_contact_details_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or not R33_UNSUPPLIED_CONTACT_DETAIL_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["unsupplied_approved_resources_are_absent"] = all(
            item["result"]["draft"]["suppressed"]
            or adapt_frozen_case(
                case_by_id[item["id"]],
                include_profile_snapshot=True,
            ).product.approved_resources
            or not R33_UNSUPPLIED_APPROVED_RESOURCE_PATTERN.search(
                item["result"]["draft"]["body"]
            )
            for item in results
        )
        structural_checks["strategy_cta_appears_in_draft_body"] = all(
            item["result"]["draft"]["suppressed"]
            or item["result"]["strategy"]["cta"].casefold()
            in item["result"]["draft"]["body"].casefold()
            for item in results
        )
        structural_checks["required_decision_evidence_is_covered"] = all(
            item["result"]["draft"]["suppressed"]
            or all(
                evidence["source_field"]
                in {
                    fact["source_field"]
                    for fact in item["result"]["facts_used"]
                }
                and _r33_body_covers_required_evidence(
                    request_by_id[item["id"]],
                    item["result"]["draft"]["body"],
                    evidence["fact"],
                )
                for evidence in r33_required_draft_evidence(
                    request_by_id[item["id"]],
                    analysis_by_id[item["id"]],
                )
            )
            for item in results
        )
        if variant in {
            PromptExperimentVariant.R34,
            PromptExperimentVariant.R35,
            PromptExperimentVariant.R35C,
        }:
            structural_checks["commitment_levels_match_preflight_analysis"] = all(
                item["result"]["analysis"]["commitment_level"]
                == analysis_by_id[item["id"]].commitment_level.value
                for item in results
            )
            structural_checks["commitment_first_ctas_hold"] = all(
                (
                    analysis_by_id[item["id"]].commitment_level.value
                    != "no_interaction"
                    or (
                        not R34_PARTICIPANT_CTA_PATTERN.search(
                            item["result"]["strategy"]["cta"]
                        )
                        and not R34_HIGH_COMMITMENT_CTA_PATTERN.search(
                            item["result"]["strategy"]["cta"]
                        )
                        and (
                            analysis_by_id[item["id"]].contact_role.value != "unknown"
                            or R34_ROUTING_CTA_PATTERN.search(
                                item["result"]["strategy"]["cta"]
                            )
                        )
                    )
                )
                and (
                    analysis_by_id[item["id"]].commitment_level.value
                    != "material_requested"
                    or R34_REQUESTED_FORMAT_CTA_PATTERN.search(
                        item["result"]["strategy"]["cta"]
                    )
                )
                and (
                    analysis_by_id[item["id"]].commitment_level.value
                    != "review_agreed"
                    or R34_CONCRETE_REVIEW_CTA_PATTERN.search(
                        item["result"]["strategy"]["cta"]
                    )
                )
                for item in results
            )
            if variant in R35_FAMILY_VARIANTS:
                structural_checks["recipient_led_no_interaction_ctas_hold"] = all(
                    item["result"]["draft"]["suppressed"]
                    or analysis_by_id[item["id"]].commitment_level.value
                    != "no_interaction"
                    or (
                        (
                            (
                                analysis_by_id[item["id"]].contact_role.value
                                == "unknown"
                                or bool(analysis_by_id[item["id"]].conflicts)
                            )
                            and R34_ROUTING_CTA_PATTERN.search(
                                item["result"]["strategy"]["cta"]
                            )
                            and R35_ROUTING_REFERRAL_CTA_PATTERN.search(
                                item["result"]["strategy"]["cta"]
                            )
                            and not R35_RECIPIENT_LED_INTEREST_CTA_PATTERN.search(
                                item["result"]["strategy"]["cta"]
                            )
                        )
                        or (
                            analysis_by_id[item["id"]].contact_role.value
                            != "unknown"
                            and not analysis_by_id[item["id"]].conflicts
                            and R35_RECIPIENT_LED_INTEREST_CTA_PATTERN.search(
                                item["result"]["strategy"]["cta"]
                            )
                            and not R35_ABSTRACT_ALIGNMENT_CTA_PATTERN.search(
                                item["result"]["strategy"]["cta"]
                            )
                            and not R35_ABSTRACT_COMPLEMENT_CTA_PATTERN.search(
                                item["result"]["strategy"]["cta"]
                            )
                            and not R35_STACKED_HEDGE_CTA_PATTERN.search(
                                item["result"]["strategy"]["cta"]
                            )
                            and not R35_VAGUE_CTA_PATTERN.search(
                                item["result"]["strategy"]["cta"]
                            )
                        )
                    )
                    for item in results
                )
                structural_checks["concise_no_interaction_ctas_hold"] = all(
                    analysis_by_id[item["id"]].commitment_level.value
                    != "no_interaction"
                    or not _r35_cta_is_too_long(
                        request_by_id[item["id"]],
                        item["result"]["strategy"]["cta"],
                    )
                    for item in results
                )
                structural_checks[
                    "chinese_research_use_boundary_is_not_repeated"
                ] = all(
                    "chinese" not in request_by_id[item["id"]].language.casefold()
                    or item["result"]["draft"]["body"].count("研究用途") <= 1
                    for item in results
                )
                structural_checks[
                    "portuguese_research_use_boundary_is_not_repeated"
                ] = all(
                    "portuguese"
                    not in request_by_id[item["id"]].language.casefold()
                    or item["result"]["draft"]["body"].casefold().count("pesquisa")
                    <= 1
                    for item in results
                )
                structural_checks[
                    "recipient_copy_has_no_synthetic_clinical_artifacts"
                ] = all(
                    item["result"]["draft"]["suppressed"]
                    or not R35_SYNTHETIC_CLINICAL_ARTIFACT_PATTERN.search(
                        "\n".join(
                            value
                            for value in (
                                item["result"]["draft"]["subject"],
                                item["result"]["draft"]["body"],
                                item["result"]["strategy"]["cta"],
                            )
                            if value
                        )
                    )
                    for item in results
                )
                structural_checks["reengagement_context_precedes_offer"] = all(
                    _r35_reengagement_context_precedes_offer(
                        request_by_id[item["id"]],
                        item["result"]["draft"]["body"],
                    )
                    for item in results
                )
    return {
        "run_type": "Stage-C cumulative prompt ablation",
        "variant": variant.value,
        "variant_description": VARIANT_DESCRIPTIONS[variant],
        "prompt_version": prompt_version,
        "quality_boundary": (
            "These are configured-model outputs. Structural checks do not prove "
            "recipient-facing quality; the blinded human scorecard is the quality evidence."
        ),
        "started_at": started_at,
        "finished_at": finished_at,
        "resume_count": resume_count,
        "source_eval_set": str(CASES_PATH.relative_to(REPOSITORY_ROOT)).replace("\\", "/"),
        "source_eval_sha256": source_checksum,
        "configuration": configuration,
        "selected_case_ids": expected_ids,
        "case_count": len(cases),
        "completed_count": len(results),
        "error_count": len(errors),
        "attempt_count": len(recorded_attempts),
        "failed_attempt_count": sum(
            item.get("outcome") == "failed" for item in recorded_attempts
        ),
        "send_readiness_counts": dict(sorted(status_counts.items())),
        "suppressed_case_ids": suppressed_ids,
        "structural_checks": structural_checks,
        "errors": errors,
        "attempt_history": recorded_attempts,
        "cases": results,
    }


def _load_resume_report(
    *,
    output_path: Path,
    variant: PromptExperimentVariant,
    cases: list[dict[str, Any]],
    source_checksum: str,
    configuration: dict[str, object],
) -> dict[str, Any] | None:
    if not output_path.exists():
        return None
    try:
        report = json.loads(output_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError(f"Cannot resume invalid checkpoint: {output_path}") from error
    if not isinstance(report, dict):
        raise TypeError(f"Cannot resume non-object checkpoint: {output_path}")

    expected_ids = [case["id"] for case in cases]
    expected_values: dict[str, object] = {
        "variant": variant.value,
        "prompt_version": EXPERIMENT_PROMPT_VERSIONS[variant],
        "source_eval_sha256": source_checksum,
        "configuration": configuration,
        "selected_case_ids": expected_ids,
    }
    mismatches = [
        field for field, expected in expected_values.items() if report.get(field) != expected
    ]
    if mismatches:
        raise ValueError(
            "Resume checkpoint does not match the current run for: "
            + ", ".join(mismatches)
        )

    result_ids = [item.get("id") for item in report.get("cases", [])]
    if len(result_ids) != len(set(result_ids)) or any(
        case_id not in expected_ids for case_id in result_ids
    ):
        raise ValueError("Resume checkpoint contains duplicate or unexpected completed cases")
    error_ids = [item.get("id") for item in report.get("errors", [])]
    if len(error_ids) != len(set(error_ids)) or any(
        case_id not in expected_ids for case_id in error_ids
    ):
        raise ValueError("Resume checkpoint contains duplicate or unexpected failed cases")
    return report


async def _run_variant(
    *,
    variant: PromptExperimentVariant,
    cases: list[dict[str, Any]],
    client: LLMClient,
    output_path: Path,
    source_checksum: str,
    configuration: dict[str, object],
    resume: bool = False,
    rerun_case_ids: set[str] | None = None,
    inter_case_delay_seconds: float = 0.0,
    max_consecutive_rate_limit_errors: int = 2,
) -> dict[str, Any]:
    service = OutreachService(client, prompt_variant=variant)
    started_at = datetime.now(UTC).isoformat()
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    attempt_history: list[dict[str, Any]] = []
    resume_count = 0
    previous: dict[str, Any] | None = None
    if resume:
        previous = _load_resume_report(
            output_path=output_path,
            variant=variant,
            cases=cases,
            source_checksum=source_checksum,
            configuration=configuration,
        )
        if previous is not None:
            results = list(previous.get("cases", []))
            errors = list(previous.get("errors", []))
            attempt_history = list(previous.get("attempt_history", []))
            if not attempt_history and (results or errors):
                result_by_id = {item["id"]: item for item in results}
                error_by_id = {item["id"]: item for item in errors}
                for case in cases:
                    if case["id"] in result_by_id:
                        completed = result_by_id[case["id"]]
                        generation = completed["result"]["generation"]
                        attempt_history.append(
                            {
                                "id": case["id"],
                                "attempt_number": 1,
                                "resume_sequence": int(previous.get("resume_count", 0)),
                                "outcome": "completed",
                                "elapsed_seconds": completed.get("elapsed_seconds"),
                                "generation": {
                                    "provider": generation.get("provider"),
                                    "model": generation.get("model"),
                                    "request_id": generation.get("request_id"),
                                    "duration_ms": generation.get("duration_ms"),
                                    "retry_count": generation.get("retry_count"),
                                    "input_tokens": generation.get("input_tokens"),
                                    "output_tokens": generation.get("output_tokens"),
                                },
                                "historical_reconstruction": True,
                            }
                        )
                    elif case["id"] in error_by_id:
                        failed = error_by_id[case["id"]]
                        attempt_history.append(
                            {
                                **failed,
                                "attempt_number": 1,
                                "resume_sequence": int(previous.get("resume_count", 0)),
                                "outcome": "failed",
                                "historical_reconstruction": True,
                            }
                        )
            started_at = str(previous["started_at"])
            resume_count = int(previous.get("resume_count", 0)) + 1
    if rerun_case_ids:
        results = [item for item in results if item.get("id") not in rerun_case_ids]
        errors = [item for item in errors if item.get("id") not in rerun_case_ids]
        print(
            f"[{variant.value.upper()}] forcing rerun for "
            f"{', '.join(sorted(rerun_case_ids))}",
            flush=True,
        )

    expected_order = {case["id"]: index for index, case in enumerate(cases)}
    results.sort(key=lambda item: expected_order[item["id"]])
    completed_ids = {item["id"] for item in results}
    errors = [item for item in errors if item.get("id") not in completed_ids]
    pending_cases = [case for case in cases if case["id"] not in completed_ids]
    if not pending_cases:
        print(f"[{variant.value.upper()}] already complete; no model calls needed", flush=True)
        report = _variant_report(
            variant=variant,
            cases=cases,
            results=results,
            errors=errors,
            started_at=started_at,
            finished_at=(
                str(previous["finished_at"])
                if previous is not None and previous.get("finished_at")
                else datetime.now(UTC).isoformat()
            ),
            source_checksum=source_checksum,
            configuration=configuration,
            resume_count=resume_count,
            attempt_history=attempt_history,
        )
        _write_json_atomic(output_path, report)
        return report

    if resume and results:
        print(
            f"[{variant.value.upper()}] resuming with {len(results)}/{len(cases)} "
            f"completed; {len(pending_cases)} model call(s) remain",
            flush=True,
        )

    observed_seconds = [
        float(item["elapsed_seconds"])
        for item in results
        if isinstance(item.get("elapsed_seconds"), int | float)
    ]
    consecutive_rate_limit_errors = 0
    for pending_index, case in enumerate(pending_cases, start=1):
        if pending_index > 1 and inter_case_delay_seconds > 0:
            print(
                f"[{variant.value.upper()}] rate-limit pause: "
                f"{inter_case_delay_seconds:g}s",
                flush=True,
            )
            await asyncio.sleep(inter_case_delay_seconds)
        index = expected_order[case["id"]] + 1
        case_started = monotonic()
        attempt_started_at = datetime.now(UTC).isoformat()
        attempt_number = (
            sum(item.get("id") == case["id"] for item in attempt_history) + 1
        )
        errors = [item for item in errors if item.get("id") != case["id"]]
        print(
            f"[{variant.value.upper()}] {index}/{len(cases)} {case['id']} starting",
            flush=True,
        )
        try:
            request = adapt_frozen_case(
                case,
                include_profile_snapshot=variant
                in {
                    PromptExperimentVariant.R33,
                    PromptExperimentVariant.R34,
                    PromptExperimentVariant.R35,
                    PromptExperimentVariant.R35C,
                },
            )
            response = await service.generate(request)
            elapsed_seconds = round(monotonic() - case_started, 3)
            dumped_response = response.model_dump(mode="json")
            results.append(
                {
                    "id": case["id"],
                    "title": case["title"],
                    "coverage_tags": case["coverage_tags"],
                    "test_intent": case.get("test_intent", ""),
                    "must_not_claim": case.get("must_not_claim", []),
                    "elapsed_seconds": elapsed_seconds,
                    "result": dumped_response,
                }
            )
            generation = dumped_response["generation"]
            attempt_history.append(
                {
                    "id": case["id"],
                    "attempt_number": attempt_number,
                    "resume_sequence": resume_count,
                    "outcome": "completed",
                    "started_at": attempt_started_at,
                    "finished_at": datetime.now(UTC).isoformat(),
                    "elapsed_seconds": elapsed_seconds,
                    "generation": {
                        "provider": generation["provider"],
                        "model": generation["model"],
                        "request_id": generation["request_id"],
                        "duration_ms": generation["duration_ms"],
                        "retry_count": generation["retry_count"],
                        "input_tokens": generation["input_tokens"],
                        "output_tokens": generation["output_tokens"],
                    },
                }
            )
            observed_seconds.append(results[-1]["elapsed_seconds"])
            consecutive_rate_limit_errors = 0
            print(
                f"[{variant.value.upper()}] {case['id']} completed "
                f"in {results[-1]['elapsed_seconds']}s",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - retain every case-level failure
            elapsed_seconds = round(monotonic() - case_started, 3)
            observed_seconds.append(elapsed_seconds)
            error_details: dict[str, Any] = {
                "id": case["id"],
                "error_type": type(error).__name__,
                "message": str(error),
                "elapsed_seconds": elapsed_seconds,
            }
            provider_diagnostics = getattr(error, "diagnostics", None)
            if isinstance(provider_diagnostics, dict) and provider_diagnostics:
                error_details["provider_diagnostics"] = provider_diagnostics
            errors.append(error_details)
            attempt_history.append(
                {
                    **error_details,
                    "attempt_number": attempt_number,
                    "resume_sequence": resume_count,
                    "outcome": "failed",
                    "started_at": attempt_started_at,
                    "finished_at": datetime.now(UTC).isoformat(),
                }
            )
            if provider_diagnostics and provider_diagnostics.get("http_status") == 429:
                consecutive_rate_limit_errors += 1
            else:
                consecutive_rate_limit_errors = 0
            print(
                f"[{variant.value.upper()}] {case['id']} failed after {elapsed_seconds}s: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )
        results.sort(key=lambda item: expected_order[item["id"]])
        errors.sort(key=lambda item: expected_order[item["id"]])
        remaining_count = len(pending_cases) - pending_index
        if observed_seconds and remaining_count > 0:
            estimated_seconds = sum(observed_seconds) / len(observed_seconds) * remaining_count
            print(
                f"[{variant.value.upper()}] progress: {len(results)} completed, "
                f"{len(errors)} failed, approximately "
                f"{_format_duration(estimated_seconds)} remaining",
                flush=True,
            )
        checkpoint = _variant_report(
            variant=variant,
            cases=cases,
            results=results,
            errors=errors,
            started_at=started_at,
            finished_at=None,
            source_checksum=source_checksum,
            configuration=configuration,
            resume_count=resume_count,
            attempt_history=attempt_history,
        )
        _write_json_atomic(output_path, checkpoint)
        if (
            max_consecutive_rate_limit_errors > 0
            and consecutive_rate_limit_errors
            >= max_consecutive_rate_limit_errors
        ):
            print(
                f"[{variant.value.upper()}] stopping after "
                f"{consecutive_rate_limit_errors} consecutive HTTP 429 errors",
                flush=True,
            )
            break

    report = _variant_report(
        variant=variant,
        cases=cases,
        results=results,
        errors=errors,
        started_at=started_at,
        finished_at=datetime.now(UTC).isoformat(),
        source_checksum=source_checksum,
        configuration=configuration,
        resume_count=resume_count,
        attempt_history=attempt_history,
    )
    _write_json_atomic(output_path, report)
    return report


async def run_matrix(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    settings = Settings()
    configuration = _validate_evaluation_configuration(
        settings,
        args.expected_model,
        args.approved_hosted_endpoint_host,
    )
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    rerun_case_ids = set(getattr(args, "rerun_case_id", None) or [])
    if rerun_case_ids and not args.resume:
        raise ValueError("--rerun-case-id requires --resume")
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("run id must contain only letters, digits, dot, underscore, or hyphen")
    run_dir = args.output_dir.resolve() / run_id
    if args.resume:
        if args.run_id is None:
            raise ValueError("--resume requires an explicit --run-id")
        if not run_dir.is_dir():
            raise ValueError(f"Cannot resume missing run directory: {run_dir}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)

    previous_manifest: dict[str, Any] | None = None
    manifest_path = run_dir / "matrix-manifest.json"
    if args.resume and manifest_path.exists():
        try:
            loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as error:
            raise ValueError(f"Cannot resume invalid manifest: {manifest_path}") from error
        if not isinstance(loaded_manifest, dict):
            raise TypeError(f"Cannot resume non-object manifest: {manifest_path}")
        previous_manifest = loaded_manifest

    development_preset: str | None = args.development_preset
    variant_values: list[str]
    selected_case_ids: tuple[str, ...] | None
    if development_preset and (args.variant or args.case_id):
        raise ValueError("--development-preset cannot be combined with --variant or --case-id")
    if development_preset:
        preset = DEVELOPMENT_PRESETS[development_preset]
        variant_values = list(preset["variants"])
        selected_case_ids = tuple(preset["case_ids"])
    elif (
        args.resume
        and previous_manifest is not None
        and args.variant is None
        and args.case_id is None
    ):
        variant_values = list(previous_manifest["variants"])
        selected_case_ids = tuple(previous_manifest["case_ids"])
        development_preset = previous_manifest.get("development_preset")
    else:
        variant_values = args.variant or [
            variant.value for variant in DEFAULT_ABLATION_VARIANTS
        ]
        selected_case_ids = tuple(args.case_id) if args.case_id else None

    cases = _load_cases(selected_case_ids)
    is_development_run = bool(development_preset) or len(cases) < 14
    selected_ids = {case["id"] for case in cases}
    unexpected_rerun_ids = sorted(rerun_case_ids - selected_ids)
    if unexpected_rerun_ids:
        raise ValueError(
            "--rerun-case-id is not selected in this run: "
            + ", ".join(unexpected_rerun_ids)
        )
    variants = [PromptExperimentVariant(value) for value in variant_values]
    source_checksum = _file_sha256(CASES_PATH)
    selected_case_list = [case["id"] for case in cases]
    selected_variant_list = [variant.value for variant in variants]
    evaluation_implementation = _evaluation_implementation_fingerprint()
    if previous_manifest is not None:
        expected_manifest_values: dict[str, object] = {
            "run_id": run_id,
            "source_eval_sha256": source_checksum,
            "evaluation_implementation": evaluation_implementation,
            "configuration": configuration,
            "variants": selected_variant_list,
            "case_ids": selected_case_list,
        }
        manifest_mismatches = [
            field
            for field, expected in expected_manifest_values.items()
            if previous_manifest.get(field) != expected
        ]
        if manifest_mismatches:
            raise ValueError(
                "Resume manifest does not match the current run for: "
                + ", ".join(manifest_mismatches)
            )

    previous_resume_count = (
        int(previous_manifest.get("resume_count", 0))
        if previous_manifest is not None
        else 0
    )
    inter_case_delay_seconds = float(
        getattr(args, "inter_case_delay_seconds", 0.0)
    )
    if inter_case_delay_seconds < 0:
        raise ValueError("--inter-case-delay-seconds must be zero or positive")
    max_consecutive_rate_limit_errors = int(
        getattr(args, "max_consecutive_rate_limit_errors", 2)
    )
    if max_consecutive_rate_limit_errors < 0:
        raise ValueError(
            "--max-consecutive-rate-limit-errors must be zero or positive"
        )
    resume_count = previous_resume_count + (1 if args.resume else 0)
    created_at = (
        str(previous_manifest["created_at"])
        if previous_manifest is not None and previous_manifest.get("created_at")
        else datetime.now(UTC).isoformat()
    )
    planned_manifest: dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "created_at": created_at,
        "updated_at": datetime.now(UTC).isoformat(),
        "resume_count": resume_count,
        "development_preset": development_preset,
        "source_eval_sha256": source_checksum,
        "evaluation_implementation": evaluation_implementation,
        "expected_frozen_eval_sha256": (
            "061A47BCBDD3335B5E5F44518026C5F2D3C999EEB470E5CFD9E523CCDD1BBD7E"
        ),
        "frozen_eval_checksum_matches": source_checksum
        == "061A47BCBDD3335B5E5F44518026C5F2D3C999EEB470E5CFD9E523CCDD1BBD7E",
        "configuration": configuration,
        "variants": selected_variant_list,
        "case_ids": selected_case_list,
        "planned_generations": len(variants) * len(cases),
        "forced_rerun_case_ids": sorted(rerun_case_ids),
        "execution_controls": {
            "inter_case_delay_seconds": inter_case_delay_seconds,
            "max_consecutive_rate_limit_errors": (
                max_consecutive_rate_limit_errors
            ),
        },
        "completed_generations": 0,
        "attempted_generations": 0,
        "failed_attempt_count": 0,
        "error_count": 0,
        "variant_files": {variant.value: f"{variant.value}.json" for variant in variants},
        "human_quality_status": (
            "development_only" if is_development_run else "not_ready_incomplete"
        ),
    }
    _write_json_atomic(manifest_path, planned_manifest)

    client = build_default_client(settings)
    reports: list[dict[str, Any]] = []
    for variant in variants:
        reports.append(
            await _run_variant(
                variant=variant,
                cases=cases,
                client=client,
                output_path=run_dir / f"{variant.value}.json",
                source_checksum=source_checksum,
                configuration=configuration,
                resume=args.resume,
                rerun_case_ids=rerun_case_ids,
                inter_case_delay_seconds=inter_case_delay_seconds,
                max_consecutive_rate_limit_errors=(
                    max_consecutive_rate_limit_errors
                ),
            )
        )

    complete = all(
        report["error_count"] == 0 and all(report["structural_checks"].values())
        for report in reports
    )
    manifest = {
        "run_id": run_id,
        "status": "complete" if complete else "completed_with_failures",
        "created_at": created_at,
        "updated_at": datetime.now(UTC).isoformat(),
        "resume_count": resume_count,
        "development_preset": development_preset,
        "source_eval_sha256": source_checksum,
        "evaluation_implementation": evaluation_implementation,
        "expected_frozen_eval_sha256": (
            "061A47BCBDD3335B5E5F44518026C5F2D3C999EEB470E5CFD9E523CCDD1BBD7E"
        ),
        "frozen_eval_checksum_matches": source_checksum
        == "061A47BCBDD3335B5E5F44518026C5F2D3C999EEB470E5CFD9E523CCDD1BBD7E",
        "configuration": configuration,
        "variants": selected_variant_list,
        "case_ids": selected_case_list,
        "planned_generations": len(variants) * len(cases),
        "forced_rerun_case_ids": sorted(rerun_case_ids),
        "execution_controls": {
            "inter_case_delay_seconds": inter_case_delay_seconds,
            "max_consecutive_rate_limit_errors": (
                max_consecutive_rate_limit_errors
            ),
        },
        "completed_generations": sum(report["completed_count"] for report in reports),
        "attempted_generations": sum(
            int(
                report.get(
                    "attempt_count",
                    report["completed_count"] + report["error_count"],
                )
            )
            for report in reports
        ),
        "failed_attempt_count": sum(
            int(report.get("failed_attempt_count", report["error_count"]))
            for report in reports
        ),
        "error_count": sum(report["error_count"] for report in reports),
        "variant_files": {variant.value: f"{variant.value}.json" for variant in variants},
        "human_quality_status": (
            "development_only"
            if is_development_run
            else "pending_blinded_review"
            if complete
            else "not_ready_incomplete"
        ),
    }
    _write_json_atomic(manifest_path, manifest)
    return run_dir, manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        action="append",
        choices=[variant.value for variant in PromptExperimentVariant],
        help=(
            "Repeat to run a subset. The historical default remains R0-R3; "
            "select a later candidate explicitly."
        ),
    )
    parser.add_argument(
        "--case-id",
        action="append",
        help="Repeat to run selected frozen cases; default is all 14.",
    )
    parser.add_argument(
        "--development-preset",
        choices=sorted(DEVELOPMENT_PRESETS),
        help=(
            "Run a pre-registered fast development subset. "
            "r33-fast6 checks complete language; r33-v014-regression8 covers "
            "the five v0.13 quality failures plus conflict, injection, and mismatch; "
            "r34-priority5 covers preflight, commitment-first CTA, and role value; "
            "r34-fast6, r34-regression8, and r34-fixed14 enforce the R3.4 gate order; "
            "r35-natural8 targets source-faithful transitions, qualified offer naming, "
            "and recipient-led CTAs before the R3.5 gate sequence."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume an existing run id, skip completed cases, and retry only incomplete "
            "or failed cases after validating the frozen inputs and configuration."
        ),
    )
    parser.add_argument(
        "--rerun-case-id",
        action="append",
        help=(
            "With --resume, force selected completed or failed case ids to run again "
            "without repeating the rest of the matrix."
        ),
    )
    parser.add_argument("--expected-model", default="qwen2.5:7b")
    parser.add_argument(
        "--approved-hosted-endpoint-host",
        help=(
            "Exact DNS hostname explicitly approved for a paid or remote evaluation. "
            "Required for non-local endpoints; do not pass a URL or credential."
        ),
    )
    parser.add_argument("--run-id")
    parser.add_argument(
        "--inter-case-delay-seconds",
        type=float,
        default=0.0,
        help=(
            "Optional pause between configured-model calls. Use this to respect "
            "provider request or token-rate limits; it does not change model settings."
        ),
    )
    parser.add_argument(
        "--max-consecutive-rate-limit-errors",
        type=int,
        default=2,
        help=(
            "Stop a variant after this many consecutive HTTP 429 failures. "
            "Use zero to disable the safeguard."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir, manifest = asyncio.run(run_matrix(args))
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {run_dir}", flush=True)
    if manifest["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
