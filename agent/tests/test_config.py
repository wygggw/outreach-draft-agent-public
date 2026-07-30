"""Fail-closed production configuration tests."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from outreach_agent.config import Settings

COMPOSE_PATH = Path(__file__).parents[1] / "compose.yaml"


def test_production_rejects_fake_provider() -> None:
    with pytest.raises(ValidationError, match="LLM_PROVIDER=fake"):
        Settings(
            app_env="production",
            app_api_key="a" * 24,
            app_enable_demo=False,
            app_enable_docs=False,
            outreach_prompt_variant="r35",
            llm_provider="fake",
        )


def test_production_rejects_weak_api_key() -> None:
    with pytest.raises(ValidationError, match="at least 24 characters"):
        Settings(
            app_env="production",
            app_api_key="too-short",
            app_enable_demo=False,
            app_enable_docs=False,
            outreach_prompt_variant="r35",
            llm_provider="openai_compatible",
            llm_base_url="https://provider.example/v1",
        )


def test_secure_production_configuration_is_accepted() -> None:
    settings = Settings(
        app_env="production",
        app_api_key="a" * 24,
        app_enable_demo=False,
        app_enable_docs=False,
        outreach_prompt_variant="r35",
        llm_provider="openai_compatible",
        llm_base_url="https://provider.example/v1",
    )

    assert settings.app_env == "production"
    assert settings.outreach_prompt_variant == "r35"


def test_production_rejects_unapproved_prompt_variant() -> None:
    with pytest.raises(
        ValidationError,
        match="OUTREACH_PROMPT_VARIANT must be r35",
    ):
        Settings(
            app_env="production",
            app_api_key="a" * 24,
            app_enable_demo=False,
            app_enable_docs=False,
            outreach_prompt_variant="baseline",
            llm_provider="openai_compatible",
            llm_base_url="https://provider.example/v1",
        )


def test_production_uses_the_current_r35_candidate_prompt() -> None:
    settings = Settings(
        app_env="production",
        app_api_key="a" * 24,
        app_enable_demo=False,
        app_enable_docs=False,
        outreach_prompt_variant="r35",
        llm_provider="openai_compatible",
        llm_base_url="https://provider.example/v1",
    )

    assert settings.outreach_prompt_variant == "r35"


def test_compose_locks_the_reviewed_prompt() -> None:
    compose = COMPOSE_PATH.read_text(encoding="utf-8")

    assert "OUTREACH_PROMPT_VARIANT: r35" in compose
    assert "LLM_REASONING_EFFORT: medium" in compose
    assert "outreach-draft-agent:final-r35-v016" in compose


def test_blank_optional_secret_does_not_enable_authentication() -> None:
    settings = Settings(
        app_api_key="",
        llm_api_key="",
        llm_base_url="",
        llm_max_output_tokens="",
        llm_temperature="",
        llm_reasoning_effort="",
        research_api_key="",
    )

    assert settings.app_api_key is None
    assert settings.llm_api_key is None
    assert settings.llm_base_url is None
    assert settings.llm_max_output_tokens is None
    assert settings.llm_temperature is None
    assert settings.llm_reasoning_effort is None
    assert settings.research_api_key is None


def test_tavily_research_requires_api_key() -> None:
    with pytest.raises(ValidationError, match="RESEARCH_API_KEY"):
        Settings(research_provider="tavily", research_api_key="")
