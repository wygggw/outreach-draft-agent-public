"""Run one bounded, local-only Ollama test through the real Stage-C pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from urllib.parse import urlsplit

from outreach_agent.config import Settings
from outreach_agent.demo_data import demo_files, demo_payload
from outreach_agent.main import build_default_client
from outreach_agent.materials import extract_material
from outreach_agent.schemas import OutreachRequest
from outreach_agent.service import OutreachService

STAGE_B_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = STAGE_B_ROOT / "tmp" / "ollama-smoke-output.json"
LOCAL_OLLAMA_HOSTS = {"127.0.0.1", "localhost", "::1"}


def load_local_ollama_settings() -> Settings:
    """Load the Stage-B environment and refuse to call a remote endpoint."""

    # `_env_file` is a BaseSettings runtime option not exposed by its mypy signature.
    settings = Settings(_env_file=STAGE_B_ROOT / ".env")  # type: ignore[call-arg]
    if settings.llm_provider != "openai_compatible":
        raise RuntimeError(
            "Set LLM_PROVIDER=openai_compatible in agent/.env before running this test."
        )
    if settings.llm_base_url is None:
        raise RuntimeError("Set LLM_BASE_URL to the local Ollama /v1 endpoint.")

    parsed = urlsplit(settings.llm_base_url)
    if parsed.hostname not in LOCAL_OLLAMA_HOSTS or parsed.port != 11434:
        raise RuntimeError("This smoke test is local-only and accepts only Ollama on port 11434.")
    return settings


async def run() -> dict[str, object]:
    """Parse all five fictional files and generate one real local-model draft."""

    settings = load_local_ollama_settings()
    extracted = [extract_material(item.filename, item.content) for item in demo_files()]
    payload = demo_payload()
    payload["reference_materials"] = [
        {
            "source_name": item.filename,
            "media_type": item.media_type,
            "content": item.content,
        }
        for item in extracted
    ]
    request = OutreachRequest.model_validate(payload)
    response = await OutreachService(build_default_client(settings)).generate(request)

    return {
        "test_note": (
            "All companies, products, people, and files in this test are fictional. "
            "The request stayed on this computer and was processed by local Ollama."
        ),
        "runtime": {
            "engine": "Ollama",
            "adapter": "OpenAI-compatible chat completions",
            "endpoint": settings.llm_base_url,
            "model": settings.llm_model,
        },
        "extraction": {
            "file_count": len(extracted),
            "formats": [item.format for item in extracted],
            "total_character_count": sum(item.character_count for item in extracted),
        },
        "generation": response.model_dump(mode="json"),
    }


def main() -> None:
    report = asyncio.run(run())
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    generation = report["generation"]
    assert isinstance(generation, dict)
    draft = generation["draft"]
    assert isinstance(draft, dict)
    summary = {
        "runtime": report["runtime"],
        "extraction": report["extraction"],
        "send_readiness": generation["send_readiness"],
        "subject": draft["subject"],
        "body": draft["body"],
        "saved_to": str(OUTPUT_PATH),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
