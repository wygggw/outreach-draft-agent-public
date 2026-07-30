"""File extraction and multipart API tests using fictional materials."""

import json
from io import BytesIO
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from docx import Document
from fastapi.testclient import TestClient
from pptx import Presentation
from pptx.util import Inches

from outreach_agent.llm import FakeLLM, LLMOutput, LLMRequest
from outreach_agent.main import create_app
from outreach_agent.materials import MaterialError, extract_material

FICTIONAL_TEXT = "Northstar BioSolutions offers fictional early process development."


def minimal_pdf(text: str) -> bytes:
    """Create a tiny text PDF without adding a test-only PDF dependency."""

    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, value in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode())
        output.extend(value)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode()
    )
    return bytes(output)


def docx_bytes(text: str) -> bytes:
    document = Document()
    document.add_heading("Fictional company profile", level=1)
    document.add_paragraph(text)
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def pptx_bytes(text: str) -> bytes:
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(8), Inches(2))
    box.text_frame.text = text
    output = BytesIO()
    presentation.save(output)
    return output.getvalue()


@pytest.mark.parametrize(
    ("filename", "raw", "format_name"),
    [
        ("company.pdf", minimal_pdf(FICTIONAL_TEXT), "pdf"),
        ("company.docx", docx_bytes(FICTIONAL_TEXT), "docx"),
        ("company.pptx", pptx_bytes(FICTIONAL_TEXT), "pptx"),
        ("company.txt", FICTIONAL_TEXT.encode(), "txt"),
        ("company.md", f"# Company\n\n{FICTIONAL_TEXT}".encode(), "markdown"),
    ],
    ids=["pdf", "docx", "pptx", "txt", "markdown"],
)
def test_extracts_all_supported_formats(
    filename: str,
    raw: bytes,
    format_name: str,
) -> None:
    result = extract_material(filename, raw)

    assert result.format == format_name
    assert "Northstar BioSolutions" in result.content
    assert result.character_count == len(result.content)


@pytest.mark.parametrize(
    ("filename", "raw", "code"),
    [
        ("company.csv", b"a,b", "unsupported_file_type"),
        ("company.pdf", b"not a pdf", "invalid_file_signature"),
        ("company.txt", b"\x00\x01", "invalid_text_file"),
    ],
)
def test_rejects_unsupported_or_invalid_files(
    filename: str,
    raw: bytes,
    code: str,
) -> None:
    with pytest.raises(MaterialError) as error_info:
        extract_material(filename, raw)

    assert error_info.value.code == code


def test_rejects_high_ratio_office_archive() -> None:
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types />")
        archive.writestr("word/document.xml", "0" * 2_000_000)

    with pytest.raises(MaterialError) as error_info:
        extract_material("archive-bomb.docx", output.getvalue())

    assert error_info.value.code == "suspicious_archive"


class CapturingLLM:
    """Record the prompt so the test can prove extracted text reaches the model."""

    def __init__(self) -> None:
        self.request: LLMRequest | None = None

    async def generate(self, request: LLMRequest) -> LLMOutput:
        self.request = request
        return LLMOutput(
            subject=None,
            body="Fictional valid body",
            angle="Fictional angle",
            rationale="Fictional rationale",
            cta="Open to comparing notes?",
            provider="capture",
            model="capture-model",
        )


def multipart_payload() -> dict[str, Any]:
    return {
        "channel": "linkedin",
        "stage": "first_touch",
        "language": "English",
        "sender_company": {"name": "Northstar BioSolutions"},
        "product": {"name": "Early process development"},
        "target_company": {"name": "Harbor Therapeutics"},
        "contact": {"name": "Maya Chen", "title": "R&D Director"},
    }


def test_extraction_endpoint_returns_inspectable_text() -> None:
    with TestClient(create_app(FakeLLM())) as client:
        response = client.post(
            "/v1/materials/extract",
            files=[
                (
                    "files",
                    ("../fictional-company.md", FICTIONAL_TEXT.encode(), "text/markdown"),
                )
            ],
        )

    assert response.status_code == 200
    result = response.json()
    assert result["materials"][0]["filename"] == "fictional-company.md"
    assert result["materials"][0]["format"] == "markdown"
    assert result["materials"][0]["content"] == FICTIONAL_TEXT


def test_generate_with_files_places_extracted_text_in_prompt() -> None:
    llm = CapturingLLM()
    with TestClient(create_app(llm)) as client:
        response = client.post(
            "/v1/outreach/generate-with-files",
            data={"payload": json.dumps(multipart_payload())},
            files=[
                (
                    "files",
                    ("fictional-company.txt", FICTIONAL_TEXT.encode(), "text/plain"),
                )
            ],
        )

    assert response.status_code == 200
    assert llm.request is not None
    assert FICTIONAL_TEXT in llm.request.user_prompt
    assert '"source_name": "fictional-company.txt"' in llm.request.user_prompt


def test_generate_with_fake_reports_uploaded_material_count() -> None:
    with TestClient(create_app(FakeLLM())) as client:
        response = client.post(
            "/v1/outreach/generate-with-files",
            data={"payload": json.dumps(multipart_payload())},
            files=[
                ("files", ("company.md", FICTIONAL_TEXT.encode(), "text/markdown")),
                ("files", ("target.txt", b"Fictional target note.", "text/plain")),
            ],
        )

    assert response.status_code == 200
    assert "2 reference material(s)" in response.json()["warnings"][1]


def test_upload_endpoint_rejects_more_than_five_files() -> None:
    files = [("files", (f"material-{index}.txt", b"fictional", "text/plain")) for index in range(6)]
    with TestClient(create_app(FakeLLM())) as client:
        response = client.post("/v1/materials/extract", files=files)

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "too_many_files"


def test_visual_demo_exposes_dual_input_workspace_and_demo_files() -> None:
    with TestClient(create_app(FakeLLM())) as client:
        page_response = client.get("/demo")
        manifest_response = client.get("/v1/demo/manifest")
        manifest = manifest_response.json()
        file_responses = [client.get(item["url"]) for item in manifest["files"]]

    assert page_response.status_code == 200
    assert "联系人信息" in page_response.text
    assert "目标公司资料" in page_response.text
    assert "一键生成 LinkedIn 站内信" in page_response.text
    assert "上传联系人资料" in page_response.text
    assert "上传公司资料" in page_response.text
    assert manifest_response.status_code == 200
    assert len(manifest["files"]) == 5
    assert all(response.status_code == 200 for response in file_responses)
