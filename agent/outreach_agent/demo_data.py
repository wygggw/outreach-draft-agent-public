"""Fictional files and input data used by the local visual demonstration."""

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from typing import Any

from docx import Document
from pptx import Presentation
from pptx.util import Inches


@dataclass(frozen=True)
class DemoFile:
    """One harmless fictional file exposed by the local demo."""

    filename: str
    media_type: str
    content: bytes
    description: str


def demo_payload() -> dict[str, Any]:
    """Return the fictional outreach request shown in the demo UI."""

    return {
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


@lru_cache(maxsize=1)
def demo_files() -> tuple[DemoFile, ...]:
    """Build five in-memory files covering every supported format."""

    company_markdown = """# Northstar BioSolutions

Northstar BioSolutions is a fictional development-services company created only
for software testing. It supports early bioprocess planning and documentation.

The company prefers calm, evidence-aware outreach and does not claim guaranteed
results.
"""

    document = Document()
    document.add_heading("Precision Development Service", level=1)
    document.add_paragraph(
        "This fictional service helps teams structure early process-development work."
    )
    document.add_paragraph(
        "Test proof point: documented review checkpoints are included in the service plan."
    )
    docx_output = BytesIO()
    document.save(docx_output)

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(8), Inches(3))
    box.text_frame.text = (
        "Fictional sales context\n"
        "Audience: R&D and process-development leaders\n"
        "Preferred CTA: compare current planning priorities"
    )
    pptx_output = BytesIO()
    presentation.save(pptx_output)

    target_note = (
        "Harbor Therapeutics is a fictional target company. "
        "The supplied test context says it is reviewing early development priorities."
    )
    contact_note = (
        "Fictional contact note: Maya Chen is provided as an R&D Director for this test only."
    )

    return (
        DemoFile(
            filename="01-company-overview.md",
            media_type="text/markdown",
            content=company_markdown.encode(),
            description="我方公司介绍",
        ),
        DemoFile(
            filename="02-product-brief.docx",
            media_type=("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            content=docx_output.getvalue(),
            description="产品与服务说明",
        ),
        DemoFile(
            filename="03-sales-context.pptx",
            media_type=(
                "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            ),
            content=pptx_output.getvalue(),
            description="销售场景与 CTA",
        ),
        DemoFile(
            filename="04-target-note.txt",
            media_type="text/plain",
            content=target_note.encode(),
            description="目标公司资料",
        ),
        DemoFile(
            filename="05-contact-note.pdf",
            media_type="application/pdf",
            content=_minimal_pdf(contact_note),
            description="联系人资料",
        ),
    )


def _minimal_pdf(text: str) -> bytes:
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
