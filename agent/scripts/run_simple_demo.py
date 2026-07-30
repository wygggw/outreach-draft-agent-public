"""Run a no-network Stage-B extraction and generation demo."""

import json
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

from fastapi.testclient import TestClient

from outreach_agent.llm import FakeLLM
from outreach_agent.main import create_app
from scripts.create_demo_materials import PROJECT_ROOT, create_materials

OUTPUT_PATH = PROJECT_ROOT / "tmp" / "simple-agent-demo-output.json"
CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


def open_multipart_files(
    stack: ExitStack,
    material_paths: list[Path],
) -> list[tuple[str, tuple[str, BinaryIO, str]]]:
    return [
        (
            "files",
            (
                path.name,
                stack.enter_context(path.open("rb")),
                CONTENT_TYPES[path.suffix.lower()],
            ),
        )
        for path in material_paths
    ]


def main() -> None:
    material_directory = create_materials()
    material_paths = sorted(material_directory.iterdir())
    payload = {
        "channel": "email",
        "stage": "first_touch",
        "language": "English",
        "sender": {
            "name": "Jordan Lee",
            "title": "Business Development Manager",
        },
        "sender_company": {
            "name": "Northstar BioSolutions",
            "description": "A fictional development-services company.",
        },
        "product": {
            "name": "Precision Development Service",
            "description": "A fictional early process-planning service.",
            "proof_points": ["Includes documented review checkpoints."],
            "approved_resources": ["One-page process-planning overview"],
        },
        "target_company": {
            "name": "Harbor Therapeutics",
            "description": "A fictional biotech reviewing early development priorities.",
        },
        "contact": {"name": "Maya Chen", "title": "R&D Director"},
        "user_instruction": "Use a calm tone and one low-pressure CTA.",
    }

    with TestClient(create_app(FakeLLM())) as client:
        with ExitStack() as stack:
            extraction_response = client.post(
                "/v1/materials/extract",
                files=open_multipart_files(stack, material_paths),
            )
        extraction_response.raise_for_status()

        with ExitStack() as stack:
            generation_response = client.post(
                "/v1/outreach/generate-with-files",
                data={"payload": json.dumps(payload)},
                files=open_multipart_files(stack, material_paths),
            )
        generation_response.raise_for_status()

    extraction = extraction_response.json()
    report = {
        "demo_note": (
            "All companies, products, and people in this demo are fictional. "
            "FakeLLM validates the pipeline, not writing quality."
        ),
        "extraction_summary": {
            "file_count": len(extraction["materials"]),
            "total_character_count": extraction["total_character_count"],
            "materials": [
                {
                    "filename": material["filename"],
                    "format": material["format"],
                    "character_count": material["character_count"],
                    "preview": material["content"][:160],
                }
                for material in extraction["materials"]
            ],
        },
        "generation": generation_response.json(),
    }
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
