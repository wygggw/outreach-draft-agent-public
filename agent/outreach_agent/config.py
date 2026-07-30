"""Application configuration with production fail-closed validation."""

from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration loaded from environment variables or a local .env file."""

    app_name: str = "Outreach Draft Agent"
    app_env: Literal["development", "test", "production"] = "development"
    app_api_key: SecretStr | None = None
    app_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    app_max_request_bytes: int = Field(default=30 * 1024 * 1024, ge=1_024, le=50 * 1024 * 1024)
    app_enable_demo: bool = True
    app_enable_docs: bool = True
    app_enable_metrics: bool = True
    app_enable_portal: bool = False
    outreach_prompt_variant: Literal["baseline", "r35"] = "baseline"
    llm_provider: Literal["fake", "openai_compatible"] = "fake"
    llm_model: str = "fake-model"
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_api_mode: Literal["chat_completions", "responses_stream"] = "chat_completions"
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_retry_backoff_base_seconds: float = Field(default=0.5, ge=0, le=30)
    llm_retry_backoff_max_seconds: float = Field(default=8.0, ge=0, le=60)
    llm_json_mode: bool = True
    llm_json_schema_mode: bool = False
    llm_embed_schema_in_prompt: bool = True
    llm_max_output_tokens: int | None = Field(default=None, ge=1, le=32_768)
    llm_temperature: float | None = Field(default=None, ge=0, le=2)
    llm_store: bool | None = None
    llm_reasoning_effort: Literal[
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ] | None = None
    research_provider: Literal["disabled", "tavily"] = "disabled"
    research_api_key: SecretStr | None = None
    research_timeout_seconds: float = Field(default=12.0, gt=0, le=60)
    research_max_results: int = Field(default=5, ge=1, le=10)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator(
        "app_api_key",
        "llm_api_key",
        "llm_base_url",
        "llm_max_output_tokens",
        "llm_temperature",
        "llm_store",
        "llm_reasoning_effort",
        "research_api_key",
        mode="before",
    )
    @classmethod
    def empty_string_is_unset(cls, value: object) -> object:
        """Allow blank optional values in the documented ``.env`` template."""

        return None if value == "" else value

    @model_validator(mode="after")
    def validate_secure_production_settings(self) -> "Settings":
        """Refuse production startup with a fake model or weak/missing API key."""

        if self.llm_retry_backoff_max_seconds < self.llm_retry_backoff_base_seconds:
            raise ValueError(
                "LLM_RETRY_BACKOFF_MAX_SECONDS must be greater than or equal to "
                "LLM_RETRY_BACKOFF_BASE_SECONDS"
            )
        if self.research_provider == "tavily" and self.research_api_key is None:
            raise ValueError("RESEARCH_API_KEY is required when RESEARCH_PROVIDER=tavily")
        if self.app_env != "production":
            return self
        if self.llm_provider == "fake":
            raise ValueError("LLM_PROVIDER=fake is not allowed when APP_ENV=production")
        if self.llm_base_url is None:
            raise ValueError("LLM_BASE_URL is required when APP_ENV=production")
        api_key = self.app_api_key.get_secret_value() if self.app_api_key is not None else ""
        if len(api_key) < 24:
            raise ValueError("APP_API_KEY must contain at least 24 characters in production")
        if self.app_enable_demo:
            raise ValueError("APP_ENABLE_DEMO must be false in production")
        if self.app_enable_docs:
            raise ValueError("APP_ENABLE_DOCS must be false in production")
        if self.outreach_prompt_variant != "r35":
            raise ValueError("OUTREACH_PROMPT_VARIANT must be r35 when APP_ENV=production")
        return self
