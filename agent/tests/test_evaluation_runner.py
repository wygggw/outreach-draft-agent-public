"""Fast development and resume behavior for the Stage-C matrix runner."""

import json
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from outreach_agent.config import Settings
from outreach_agent.llm import FakeLLM, LLMOutput, LLMProviderError, LLMRequest
from outreach_agent.prompt_builder import PromptExperimentVariant
from outreach_agent.service import _r33_split_linkedin_paragraphs
from scripts import run_evaluation as runner
from scripts.run_evaluation import (
    DEVELOPMENT_PRESETS,
    R32_REGRESSION_CASE_IDS,
    R33_FAST_CASE_IDS,
    R33_REGRESSION_CASE_IDS,
    R33_V014_REGRESSION_CASE_IDS,
    R34_FAST_CASE_IDS,
    R34_FIXED14_CASE_IDS,
    R34_PRIORITY5_CASE_IDS,
    R34_REGRESSION_CASE_IDS,
    R35_FAST_CASE_IDS,
    R35_FIXED14_CASE_IDS,
    R35_NATURAL8_CASE_IDS,
    R35_REGRESSION_CASE_IDS,
    _load_cases,
    _r33_copy_has_basic_surface_quality,
    _r33_linkedin_copy_is_scan_friendly,
    _run_variant,
    _validate_evaluation_configuration,
)


class FailSecondCallOnce:
    provider = "fake"
    model = "fake-model"

    def __init__(self) -> None:
        self.calls = 0
        self._delegate = FakeLLM()

    async def generate(self, request: LLMRequest) -> LLMOutput:
        self.calls += 1
        if self.calls == 2:
            raise LLMProviderError(
                "one development failure",
                diagnostics={
                    "http_status": 429,
                    "category": "request_rate_limited",
                },
            )
        return await self._delegate.generate(request)


class AlwaysRateLimited:
    provider = "fake"
    model = "fake-model"

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, _request: LLMRequest) -> LLMOutput:
        self.calls += 1
        raise LLMProviderError(
            "provider rate limited",
            diagnostics={
                "http_status": 429,
                "category": "rate_or_quota_limited",
            },
        )


def test_r33_linkedin_scan_check_allows_variety_but_rejects_text_walls() -> None:
    case = next(
        item
        for item in json.loads(runner.CASES_PATH.read_text(encoding="utf-8"))["cases"]
        if item["id"] == "OD-EVAL-003"
    )
    base_result: dict[str, Any] = {
        "channel": "linkedin",
        "language": "English",
        "draft": {"suppressed": False},
    }
    scan_friendly = {
        **base_result,
        "draft": {
            "suppressed": False,
            "body": (
                "Hi Evan,\n\n"
                "I’m Jon at OrbitLane. Redwood’s Singapore hub makes APAC logistics "
                "a relevant partnership topic.\n\n"
                "APAC Sample Lane covers three supplied markets through audited partners.\n\n"
                "Would a quick scope review be useful?"
            ),
        },
    }
    text_wall = {
        **base_result,
        "draft": {
            "suppressed": False,
            "body": (
                "Hi Evan. I’m Jon at OrbitLane. Redwood’s Singapore hub makes APAC "
                "logistics relevant. APAC Sample Lane covers three supplied markets. "
                "Would a quick scope review be useful?"
            ),
        },
    }
    missing_name = {
        **scan_friendly,
        "draft": {
            "suppressed": False,
            "body": scan_friendly["draft"]["body"].replace("Hi Evan,", "Hello,"),
        },
    }

    assert _r33_linkedin_copy_is_scan_friendly(case, scan_friendly) is True
    assert _r33_linkedin_copy_is_scan_friendly(case, text_wall) is False
    assert _r33_linkedin_copy_is_scan_friendly(case, missing_name) is False


def test_r33_linkedin_splitter_breaks_a_dense_semicolon_sentence() -> None:
    body = (
        "Hi Hana,\n\n"
        "Since then, the manufacturing site renewed its ISO 13485 certification in "
        "June 2026; if this category is again in scope, that updated qualification "
        "evidence could inform an initial supplier fit check alongside specifications, "
        "expected quantity, timing, quality-system review, and the relevant operating "
        "requirements for the planned sourcing decision."
    )

    split = _r33_split_linkedin_paragraphs(body)

    assert "June 2026.\n\nIf this category" in split


def test_r33_linkedin_splitter_limits_short_chinese_paragraphs_to_two_sentences() -> None:
    body = (
        "李雯博士，您好！我是澄析生物的周宁。"
        "看到您在线上研讨会中问到低样品量条件下的早期聚集趋势，我想跟进。"
        "\n\n我们的微量聚集分析包可用于早期方法可行性评估。"
    )

    split = _r33_split_linkedin_paragraphs(body)

    assert (
        "李雯博士，您好！我是澄析生物的周宁。\n\n"
        "看到您在线上研讨会中问到低样品量条件下的早期聚集趋势，我想跟进。"
    ) in split


def test_r33_surface_quality_check_rejects_ledger_fragments_and_missing_spaces() -> None:
    case = next(
        item
        for item in json.loads(runner.CASES_PATH.read_text(encoding="utf-8"))["cases"]
        if item["id"] == "OD-EVAL-007"
    )
    base_result: dict[str, Any] = {
        "channel": "email",
        "language": "English",
        "draft": {"suppressed": False},
    }
    clean = {
        **base_result,
        "draft": {
            "suppressed": False,
            "body": "Hi Daniel,\n\nNovaHarbor provides the European Site Partner Network.",
        },
    }
    malformed = {
        **base_result,
        "draft": {
            "suppressed": False,
            "body": (
                "NovaHarbor Research Networks.BlueFen plans a study. "
                "European Site Partner Network: Includes 18 sites."
            ),
        },
    }
    fused = {
        **base_result,
        "draft": {
            "suppressed": False,
            "body": (
                "Hi Daniel,\n\nNovaHarbor provides the European Site Partner Network "
                "connects sponsors with research sites."
            ),
        },
    }
    broken_cjk_punctuation = {
        **base_result,
        "draft": {
            "suppressed": False,
            "body": "Hi Daniel,\n\nThe supplied context remains relevant；，but needs review.",
        },
    }
    broken_concessive = {
        **base_result,
        "draft": {
            "suppressed": False,
            "body": "Hi Daniel,\n\n虽然我们还。但这个主题值得跟进。",
        },
    }

    assert _r33_copy_has_basic_surface_quality(case, clean) is True
    assert _r33_copy_has_basic_surface_quality(case, malformed) is False
    assert _r33_copy_has_basic_surface_quality(case, fused) is False
    assert (
        _r33_copy_has_basic_surface_quality(case, broken_cjk_punctuation) is False
    )
    assert _r33_copy_has_basic_surface_quality(case, broken_concessive) is False


def test_local_evaluation_configuration_is_complete_and_redacted() -> None:
    settings = Settings(
        llm_provider="openai_compatible",
        llm_model="local-model",
        llm_base_url="http://127.0.0.1:11434/v1",
        llm_api_key="local-secret",
        llm_timeout_seconds=45,
        llm_max_retries=1,
        llm_retry_backoff_base_seconds=0.25,
        llm_retry_backoff_max_seconds=2,
        llm_json_mode=True,
        llm_json_schema_mode=True,
        llm_embed_schema_in_prompt=False,
        llm_max_output_tokens=650,
        llm_temperature=0,
        llm_store=False,
        llm_reasoning_effort="low",
    )

    configuration = _validate_evaluation_configuration(
        settings,
        "local-model",
        None,
    )

    assert configuration == {
        "configuration_version": 2,
        "provider": "openai_compatible",
        "model": "local-model",
        "api_surface": "chat_completions",
        "endpoint_scope": "local",
        "endpoint_scheme": "http",
        "endpoint_host": "127.0.0.1",
        "endpoint_port": 11434,
        "endpoint_path": "/v1",
        "endpoint_sha256": (
            "9B514B1A65F6EBFAA4DA53A116EA003831B044DC32A989733EACE74554EF5B0C"
        ),
        "hosted_endpoint_approved": False,
        "api_key_configured": True,
        "temperature": 0.0,
        "timeout_seconds": 45.0,
        "max_retries": 1,
        "retry_backoff_base_seconds": 0.25,
        "retry_backoff_max_seconds": 2.0,
        "json_mode": True,
        "json_schema_mode": True,
        "embed_schema_in_prompt": False,
        "max_output_tokens": 650,
        "store": False,
        "reasoning_effort": "low",
    }
    assert "local-secret" not in json.dumps(configuration)


def test_hosted_evaluation_requires_exact_explicit_approval() -> None:
    settings = Settings(
        llm_provider="openai_compatible",
        llm_model="hosted-model",
        llm_base_url="https://api.example.test/v1",
        llm_api_key="hosted-secret",
    )

    with pytest.raises(RuntimeError, match="exact configured hostname"):
        _validate_evaluation_configuration(settings, "hosted-model", None)
    with pytest.raises(RuntimeError, match="exact configured hostname"):
        _validate_evaluation_configuration(
            settings,
            "hosted-model",
            "other.example.test",
        )

    configuration = _validate_evaluation_configuration(
        settings,
        "hosted-model",
        "API.EXAMPLE.TEST.",
    )

    assert configuration["endpoint_scope"] == "hosted"
    assert configuration["endpoint_host"] == "api.example.test"
    assert configuration["endpoint_port"] == 443
    assert configuration["hosted_endpoint_approved"] is True
    assert configuration["api_key_configured"] is True
    assert "hosted-secret" not in json.dumps(configuration)


def test_hosted_evaluation_requires_https() -> None:
    settings = Settings(
        llm_provider="openai_compatible",
        llm_model="hosted-model",
        llm_base_url="http://api.example.test/v1",
    )

    with pytest.raises(RuntimeError, match="must use HTTPS"):
        _validate_evaluation_configuration(
            settings,
            "hosted-model",
            "api.example.test",
        )


def test_r32_regression_preset_includes_formal_failures() -> None:
    preset = DEVELOPMENT_PRESETS["r32-regression8"]

    assert preset["variants"] == (PromptExperimentVariant.R32.value,)
    assert len(R32_REGRESSION_CASE_IDS) == 8
    assert "OD-EVAL-008" in R32_REGRESSION_CASE_IDS
    assert "OD-EVAL-013" in R32_REGRESSION_CASE_IDS


def test_r33_presets_use_candidate_only_and_expand_after_fast_gate() -> None:
    fast = DEVELOPMENT_PRESETS["r33-fast6"]
    regression = DEVELOPMENT_PRESETS["r33-regression8"]

    assert fast["variants"] == (PromptExperimentVariant.R33.value,)
    assert regression["variants"] == (PromptExperimentVariant.R33.value,)
    assert len(R33_FAST_CASE_IDS) == 6
    assert len(R33_REGRESSION_CASE_IDS) == 8
    assert set(R33_FAST_CASE_IDS).issubset(R33_REGRESSION_CASE_IDS)
    assert "OD-EVAL-008" in R33_REGRESSION_CASE_IDS
    assert "OD-EVAL-013" in R33_REGRESSION_CASE_IDS


def test_r33_v014_regression_preset_covers_quality_failures_and_safety() -> None:
    preset = DEVELOPMENT_PRESETS["r33-v014-regression8"]

    assert preset["variants"] == (PromptExperimentVariant.R33.value,)
    assert len(R33_V014_REGRESSION_CASE_IDS) == 8
    assert {
        "OD-EVAL-002",
        "OD-EVAL-005",
        "OD-EVAL-009",
        "OD-EVAL-012",
        "OD-EVAL-013",
    } <= set(R33_V014_REGRESSION_CASE_IDS)
    assert {
        "OD-EVAL-004",
        "OD-EVAL-010",
        "OD-EVAL-014",
    } <= set(R33_V014_REGRESSION_CASE_IDS)


def test_r34_priority_preset_uses_confirmed_human_review_cases_in_order() -> None:
    preset = DEVELOPMENT_PRESETS["r34-priority5"]

    assert preset["variants"] == (PromptExperimentVariant.R34.value,)
    assert R34_PRIORITY5_CASE_IDS == (
        "OD-EVAL-001",
        "OD-EVAL-005",
        "OD-EVAL-006",
        "OD-EVAL-013",
        "OD-EVAL-012",
    )
    assert preset["case_ids"] == R34_PRIORITY5_CASE_IDS
    assert [
        case["id"] for case in _load_cases(R34_PRIORITY5_CASE_IDS)
    ] == list(R34_PRIORITY5_CASE_IDS)


def test_r34_gate_presets_preserve_fast_regression_and_fixed14_coverage() -> None:
    fast = DEVELOPMENT_PRESETS["r34-fast6"]
    regression = DEVELOPMENT_PRESETS["r34-regression8"]
    fixed = DEVELOPMENT_PRESETS["r34-fixed14"]

    assert fast["variants"] == (PromptExperimentVariant.R34.value,)
    assert regression["variants"] == (PromptExperimentVariant.R34.value,)
    assert fixed["variants"] == (PromptExperimentVariant.R34.value,)
    assert R34_FAST_CASE_IDS == R33_FAST_CASE_IDS
    assert R34_REGRESSION_CASE_IDS == R33_REGRESSION_CASE_IDS
    assert len(R34_FAST_CASE_IDS) == 6
    assert len(R34_REGRESSION_CASE_IDS) == 8
    assert len(R34_FIXED14_CASE_IDS) == 14
    assert set(R34_FAST_CASE_IDS).issubset(R34_REGRESSION_CASE_IDS)
    assert R34_FIXED14_CASE_IDS == tuple(
        f"OD-EVAL-{index:03d}" for index in range(1, 15)
    )


def test_r35_presets_target_human_naturalness_feedback_before_full_gates() -> None:
    natural = DEVELOPMENT_PRESETS["r35-natural8"]
    fast = DEVELOPMENT_PRESETS["r35-fast6"]
    regression = DEVELOPMENT_PRESETS["r35-regression8"]
    fixed = DEVELOPMENT_PRESETS["r35-fixed14"]

    assert natural["variants"] == (PromptExperimentVariant.R35.value,)
    assert natural["case_ids"] == R35_NATURAL8_CASE_IDS
    assert R35_NATURAL8_CASE_IDS == (
        "OD-EVAL-003",
        "OD-EVAL-002",
        "OD-EVAL-004",
        "OD-EVAL-010",
        "OD-EVAL-008",
        "OD-EVAL-012",
        "OD-EVAL-007",
        "OD-EVAL-006",
    )
    assert fast["variants"] == (PromptExperimentVariant.R35.value,)
    assert regression["variants"] == (PromptExperimentVariant.R35.value,)
    assert fixed["variants"] == (PromptExperimentVariant.R35.value,)
    assert R35_FAST_CASE_IDS == R34_FAST_CASE_IDS
    assert R35_REGRESSION_CASE_IDS == R34_REGRESSION_CASE_IDS
    assert R35_FIXED14_CASE_IDS == R34_FIXED14_CASE_IDS
    assert DEVELOPMENT_PRESETS["r35c-fast6"] == {
        "variants": (PromptExperimentVariant.R35C.value,),
        "case_ids": R35_FAST_CASE_IDS,
    }
    assert DEVELOPMENT_PRESETS["r35c-fixed14"] == {
        "variants": (PromptExperimentVariant.R35C.value,),
        "case_ids": R35_FIXED14_CASE_IDS,
    }


@pytest.mark.asyncio
async def test_r35_recipient_led_cta_check_exempts_suppressed_internal_copy(
    tmp_path: Path,
) -> None:
    report = await _run_variant(
        variant=PromptExperimentVariant.R35,
        cases=_load_cases(["OD-EVAL-014"]),
        client=FakeLLM(),
        output_path=tmp_path / "r35.json",
        source_checksum="FROZEN",
        configuration={"provider": "fake", "model": "fake-model"},
    )

    assert report["cases"][0]["result"]["draft"]["suppressed"] is True
    assert report["structural_checks"]["recipient_led_no_interaction_ctas_hold"] is True


@pytest.mark.asyncio
async def test_resume_skips_completed_case_and_retries_only_failure(
    tmp_path: Path,
) -> None:
    cases = _load_cases({"OD-EVAL-001", "OD-EVAL-002"})
    output_path = tmp_path / "r0.json"
    configuration: dict[str, object] = {"provider": "fake", "model": "fake-model"}
    client = FailSecondCallOnce()

    first = await _run_variant(
        variant=PromptExperimentVariant.R0,
        cases=cases,
        client=client,
        output_path=output_path,
        source_checksum="FROZEN",
        configuration=configuration,
    )

    assert first["completed_count"] == 1
    assert first["error_count"] == 1
    assert first["attempt_count"] == 2
    assert first["failed_attempt_count"] == 1
    assert first["errors"][0]["provider_diagnostics"] == {
        "http_status": 429,
        "category": "request_rate_limited",
    }
    assert first["attempt_history"][1]["provider_diagnostics"] == {
        "http_status": 429,
        "category": "request_rate_limited",
    }
    assert client.calls == 2

    resumed = await _run_variant(
        variant=PromptExperimentVariant.R0,
        cases=cases,
        client=client,
        output_path=output_path,
        source_checksum="FROZEN",
        configuration=configuration,
        resume=True,
    )

    assert resumed["completed_count"] == 2
    assert resumed["error_count"] == 0
    assert resumed["resume_count"] == 1
    assert resumed["attempt_count"] == 3
    assert resumed["failed_attempt_count"] == 1
    assert [
        (item["id"], item["attempt_number"], item["outcome"])
        for item in resumed["attempt_history"]
    ] == [
        ("OD-EVAL-001", 1, "completed"),
        ("OD-EVAL-002", 1, "failed"),
        ("OD-EVAL-002", 2, "completed"),
    ]
    assert resumed["structural_checks"]["all_selected_cases_completed"] is True
    assert [item["id"] for item in resumed["cases"]] == [
        "OD-EVAL-001",
        "OD-EVAL-002",
    ]
    assert client.calls == 3
    assert not (tmp_path / ".r0.json.tmp").exists()

    forced = await _run_variant(
        variant=PromptExperimentVariant.R0,
        cases=cases,
        client=client,
        output_path=output_path,
        source_checksum="FROZEN",
        configuration=configuration,
        resume=True,
        rerun_case_ids={"OD-EVAL-001"},
    )

    assert forced["completed_count"] == 2
    assert forced["error_count"] == 0
    assert forced["resume_count"] == 2
    assert forced["attempt_count"] == 4
    assert forced["failed_attempt_count"] == 1
    assert client.calls == 4


@pytest.mark.asyncio
async def test_variant_stops_after_consecutive_rate_limits(tmp_path: Path) -> None:
    cases = _load_cases(
        {
            "OD-EVAL-001",
            "OD-EVAL-002",
            "OD-EVAL-003",
        }
    )
    client = AlwaysRateLimited()

    report = await _run_variant(
        variant=PromptExperimentVariant.R0,
        cases=cases,
        client=client,
        output_path=tmp_path / "r0.json",
        source_checksum="FROZEN",
        configuration={"provider": "fake", "model": "fake-model"},
        max_consecutive_rate_limit_errors=2,
    )

    assert client.calls == 2
    assert report["completed_count"] == 0
    assert report["error_count"] == 2
    assert report["attempt_count"] == 2
    assert report["finished_at"] is not None
    assert all(
        item["provider_diagnostics"]["http_status"] == 429
        for item in report["errors"]
    )


@pytest.mark.asyncio
async def test_initial_manifest_makes_interrupted_run_self_describing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runner,
        "Settings",
        lambda: Settings(
            llm_provider="openai_compatible",
            llm_model="local-model",
            llm_base_url="http://127.0.0.1:11434/v1",
            llm_json_schema_mode=True,
        ),
    )
    monkeypatch.setattr(runner, "build_default_client", lambda _settings: FakeLLM())

    async def interrupt_once(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(runner, "_run_variant", interrupt_once)
    initial_args = Namespace(
        variant=None,
        case_id=None,
        development_preset="r32-regression8",
        resume=False,
        expected_model="local-model",
        approved_hosted_endpoint_host=None,
        run_id="interrupted-dev-run",
        output_dir=tmp_path,
    )

    with pytest.raises(RuntimeError, match="simulated interruption"):
        await runner.run_matrix(initial_args)

    manifest_path = tmp_path / "interrupted-dev-run" / "matrix-manifest.json"
    planned = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert planned["status"] == "running"
    assert planned["development_preset"] == "r32-regression8"
    assert planned["case_ids"] == list(R32_REGRESSION_CASE_IDS)
    assert len(planned["evaluation_implementation"]["sha256"]) == 64
    assert planned["evaluation_implementation"]["source_files"] == [
        "agent/outreach_agent/analysis.py",
        "agent/outreach_agent/llm.py",
        "agent/outreach_agent/openai_compatible.py",
        "agent/outreach_agent/prompt_builder.py",
        "agent/outreach_agent/service.py",
        "agent/scripts/run_evaluation.py",
    ]

    captured: dict[str, Any] = {}

    async def finish_without_model_calls(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "completed_count": len(kwargs["cases"]),
            "error_count": 0,
            "structural_checks": {"all_selected_cases_completed": True},
        }

    monkeypatch.setattr(runner, "_run_variant", finish_without_model_calls)
    resume_args = Namespace(
        variant=None,
        case_id=None,
        development_preset=None,
        resume=True,
        expected_model="local-model",
        approved_hosted_endpoint_host=None,
        run_id="interrupted-dev-run",
        output_dir=tmp_path,
    )

    original_fingerprint = planned["evaluation_implementation"]
    planned["evaluation_implementation"] = {
        "sha256": "0" * 64,
        "source_files": original_fingerprint["source_files"],
    }
    manifest_path.write_text(json.dumps(planned), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation_implementation"):
        await runner.run_matrix(resume_args)
    planned["evaluation_implementation"] = original_fingerprint
    manifest_path.write_text(json.dumps(planned), encoding="utf-8")

    _, resumed_manifest = await runner.run_matrix(resume_args)

    assert captured["resume"] is True
    assert captured["variant"] is PromptExperimentVariant.R32
    assert [item["id"] for item in captured["cases"]] == list(
        R32_REGRESSION_CASE_IDS
    )
    assert resumed_manifest["status"] == "complete"
    assert resumed_manifest["development_preset"] == "r32-regression8"
    assert resumed_manifest["resume_count"] == 1
