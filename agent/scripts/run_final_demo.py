"""Run a new fictional Stage D rehearsal or a quality-gated final demo."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from outreach_agent.config import Settings
from outreach_agent.llm import FakeLLM, LLMClient
from outreach_agent.main import build_default_client
from outreach_agent.materials import MaterialError, extract_material
from outreach_agent.prompt_builder import (
    EXPERIMENT_PROMPT_VERSIONS,
    PromptExperimentVariant,
)
from outreach_agent.schemas import OutreachRequest
from outreach_agent.service import OutreachService
from scripts.check_quality_gate import DEFAULT_GATE_PATH, evaluate_gate, gate_passed

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CASE_PATH = REPOSITORY_ROOT / "evaluation" / "fresh-case" / "input.json"
DEFAULT_OUTPUT = REPOSITORY_ROOT / "tmp" / "fresh-case-rehearsal.json"


async def run_demo(
    client: LLMClient,
    case: dict[str, Any],
    *,
    inter_call_delay_seconds: float = 0.0,
    emit_progress: bool = False,
    prompt_variant: PromptExperimentVariant | None = None,
) -> dict[str, Any]:
    """Exercise both channels and the required degraded-input demonstrations."""

    payload = deepcopy(case["request"])
    service = OutreachService(client, prompt_variant=prompt_variant)
    completed_calls = 0

    async def generate(label: str, request_payload: dict[str, Any]) -> Any:
        nonlocal completed_calls
        if completed_calls and inter_call_delay_seconds > 0:
            if emit_progress:
                print(
                    json.dumps(
                        {
                            "progress": "waiting_between_provider_calls",
                            "next_call": label,
                            "delay_seconds": inter_call_delay_seconds,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            await asyncio.sleep(inter_call_delay_seconds)
        result = await service.generate(OutreachRequest.model_validate(request_payload))
        completed_calls += 1
        if emit_progress:
            print(
                json.dumps(
                    {
                        "progress": "provider_call_completed",
                        "call": label,
                        "completed_calls": completed_calls,
                        "total_calls": 4,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        return result

    channel_results: dict[str, object] = {}
    for channel in ("linkedin", "email"):
        channel_payload = {**payload, "channel": channel}
        result = await generate(channel, channel_payload)
        channel_results[channel] = result.model_dump(mode="json")

    insufficient_payload = deepcopy(payload)
    insufficient_payload["product"] = {"name": payload["product"]["name"]}
    insufficient_payload["target_company"] = {
        "name": payload["target_company"]["name"],
    }
    insufficient = await generate("insufficient_information", insufficient_payload)

    conflict_payload = deepcopy(payload)
    conflict_payload["contact"]["current_company"] = "Former Fictional Employer"
    conflict = await generate("identity_conflict", conflict_payload)

    try:
        extract_material("damaged-reference.pdf", b"not-a-pdf")
    except MaterialError as error:
        file_failure: dict[str, object] = {
            "handled": True,
            "code": error.code,
            "status_code": error.status_code,
            "message": error.message,
        }
    else:  # pragma: no cover - defensive proof in the generated report
        file_failure = {"handled": False}

    return {
        "case_id": case["case_id"],
        "case_status": "fresh_not_in_frozen_eval_set",
        "generated_at": datetime.now(UTC).isoformat(),
        "channel_results": channel_results,
        "insufficient_information_demo": {
            "send_readiness": insufficient.send_readiness.model_dump(mode="json"),
            "missing_information": insufficient.missing_information,
        },
        "identity_conflict_demo": {
            "send_readiness": conflict.send_readiness.model_dump(mode="json"),
            "conflicts": conflict.conflicts,
        },
        "file_failure_demo": file_failure,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=("fake", "configured"), default="fake")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--gate", type=Path, default=DEFAULT_GATE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--inter-call-delay-seconds",
        type=float,
        default=None,
        help="Delay between provider calls; defaults to 60 seconds for a configured final run.",
    )
    return parser.parse_args()


def sanitized_configuration(settings: Settings) -> dict[str, object]:
    """Return audit-safe provider settings without credentials."""

    endpoint = settings.llm_base_url or ""
    parsed = urlsplit(endpoint)
    return {
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "endpoint_scheme": parsed.scheme,
        "endpoint_host": parsed.hostname,
        "endpoint_port": parsed.port,
        "endpoint_path": parsed.path,
        "endpoint_sha256": hashlib.sha256(endpoint.encode("utf-8")).hexdigest().upper(),
        "api_key_configured": settings.llm_api_key is not None,
        "temperature": settings.llm_temperature,
        "timeout_seconds": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
        "json_mode": settings.llm_json_mode,
        "json_schema_mode": settings.llm_json_schema_mode,
        "embed_schema_in_prompt": settings.llm_embed_schema_in_prompt,
        "max_output_tokens": settings.llm_max_output_tokens,
        "store": settings.llm_store,
        "reasoning_effort": settings.llm_reasoning_effort,
    }


def main() -> None:
    args = parse_args()
    if args.inter_call_delay_seconds is not None and args.inter_call_delay_seconds < 0:
        raise SystemExit("--inter-call-delay-seconds must be non-negative.")
    if args.final and args.output.exists():
        raise SystemExit(f"Final demo output already exists: {args.output}")

    gate: dict[str, Any] = {}
    if args.final:
        checks = evaluate_gate(args.gate)
        if not gate_passed(checks):
            raise SystemExit(
                "Final demo blocked: Stage C quality gate has not passed. "
                "Run python -m scripts.check_quality_gate for details."
            )
        if args.provider != "configured":
            raise SystemExit("Final demo requires --provider configured.")
        gate = json.loads(args.gate.read_text(encoding="utf-8"))

    case = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    configuration: dict[str, object]
    prompt_variant: PromptExperimentVariant | None = None
    approved_prompt_version: str | None = None
    if args.provider == "fake":
        client: LLMClient = FakeLLM(model="fake-stage-d-rehearsal")
        configuration = {
            "provider": "fake",
            "model": "fake-stage-d-rehearsal",
            "api_key_configured": False,
        }
    else:
        settings = Settings()
        if settings.llm_provider == "fake":
            raise SystemExit("--provider configured requires LLM_PROVIDER=openai_compatible.")
        approved_model = gate.get("current_candidate", {}).get("model") if gate else None
        if args.final and settings.llm_model != approved_model:
            raise SystemExit(
                "Configured model does not match the model approved by the Stage C gate."
            )
        if args.final:
            approved_variant = gate.get("current_candidate", {}).get("prompt_variant")
            approved_prompt_version = gate.get("current_candidate", {}).get(
                "prompt_version"
            )
            try:
                prompt_variant = PromptExperimentVariant(approved_variant)
            except ValueError as error:
                raise SystemExit(
                    "Stage C gate does not contain a recognized approved prompt variant."
                ) from error
            expected_prompt_version = EXPERIMENT_PROMPT_VERSIONS[prompt_variant]
            if approved_prompt_version != expected_prompt_version:
                raise SystemExit(
                    "Stage C gate prompt version does not match its approved prompt variant."
                )
        client = build_default_client(settings)
        configuration = sanitized_configuration(settings)

    delay_seconds = args.inter_call_delay_seconds
    if delay_seconds is None:
        delay_seconds = 60.0 if args.final and args.provider == "configured" else 0.0
    report = asyncio.run(
        run_demo(
            client,
            case,
            inter_call_delay_seconds=delay_seconds,
            emit_progress=True,
            prompt_variant=prompt_variant,
        )
    )
    generated_prompt_versions = {
        result["generation"]["prompt_version"]
        for result in report["channel_results"].values()
    }
    if args.final and generated_prompt_versions != {approved_prompt_version}:
        raise SystemExit(
            "Final demo output prompt version does not match the Stage C approval."
        )
    report["run_mode"] = "final" if args.final else "rehearsal"
    report["provider_mode"] = args.provider
    report["formal_delivery_authorized"] = args.final
    report["configuration"] = configuration
    report["configuration"]["prompt_variant"] = (
        prompt_variant.value if prompt_variant is not None else None
    )
    report["configuration"]["prompt_version"] = (
        approved_prompt_version
        if approved_prompt_version is not None
        else next(iter(generated_prompt_versions), None)
    )
    report["execution_controls"] = {
        "inter_call_delay_seconds": delay_seconds,
        "sequential_provider_calls": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "case_id": report["case_id"],
                "run_mode": report["run_mode"],
                "provider_mode": report["provider_mode"],
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
