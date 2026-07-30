"""Bounded in-memory extraction for supported reference-material formats."""

import asyncio
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any
from zipfile import BadZipFile, ZipFile

from docx import Document
from fastapi import UploadFile
from pptx import Presentation
from pypdf import PdfReader

MAX_FILES = 5
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_EXTRACTED_CHARS_PER_FILE = 50_000
MAX_TOTAL_EXTRACTED_CHARS = 100_000
PARSE_TIMEOUT_SECONDS = 5.0
MAX_ARCHIVE_ENTRIES = 500
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_ARCHIVE_COMPRESSION_RATIO = 100
MAX_PDF_PAGES = 200

SUPPORTED_FORMATS = {
    ".pdf": ("pdf", "application/pdf"),
    ".docx": (
        "docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    ".pptx": (
        "pptx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ),
    ".txt": ("txt", "text/plain"),
    ".md": ("markdown", "text/markdown"),
    ".markdown": ("markdown", "text/markdown"),
}


class MaterialError(RuntimeError):
    """A safe upload or extraction error that can be returned to callers."""

    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ExtractedMaterial:
    """Normalized text extracted from one uploaded file."""

    filename: str
    format: str
    media_type: str
    content: str

    @property
    def character_count(self) -> int:
        return len(self.content)


async def extract_uploads(files: list[UploadFile]) -> tuple[ExtractedMaterial, ...]:
    """Read and extract uploads without persisting them to disk."""

    if not files:
        raise MaterialError("files_required", "Upload at least one reference file.", 422)
    if len(files) > MAX_FILES:
        raise MaterialError(
            "too_many_files",
            f"Upload at most {MAX_FILES} files per request.",
            413,
        )

    results: list[ExtractedMaterial] = []
    total_upload_bytes = 0
    total_extracted_characters = 0

    for upload in files:
        filename = _safe_filename(upload.filename)
        raw = await upload.read(MAX_FILE_SIZE_BYTES + 1)
        await upload.close()

        if len(raw) > MAX_FILE_SIZE_BYTES:
            raise MaterialError(
                "file_too_large",
                f"{filename} exceeds the 10 MB per-file limit.",
                413,
            )
        total_upload_bytes += len(raw)
        if total_upload_bytes > MAX_TOTAL_UPLOAD_BYTES:
            raise MaterialError(
                "uploads_too_large",
                "Combined uploaded files exceed the 25 MB request limit.",
                413,
            )

        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(extract_material, filename, raw),
                timeout=PARSE_TIMEOUT_SECONDS,
            )
        except TimeoutError as error:
            raise MaterialError(
                "parse_timeout",
                f"{filename} could not be parsed within the time limit.",
                422,
            ) from error

        total_extracted_characters += result.character_count
        if total_extracted_characters > MAX_TOTAL_EXTRACTED_CHARS:
            raise MaterialError(
                "extracted_text_too_large",
                "Combined extracted text exceeds the 100000 character limit.",
                413,
            )
        results.append(result)

    return tuple(results)


def extract_material(filename: str, raw: bytes) -> ExtractedMaterial:
    """Extract normalized text from one supported in-memory file."""

    if not raw:
        raise MaterialError("empty_file", f"{filename} is empty.", 422)

    suffix = PurePosixPath(filename.lower()).suffix
    format_details = SUPPORTED_FORMATS.get(suffix)
    if format_details is None:
        supported = "PDF, DOCX, PPTX, TXT, and Markdown"
        raise MaterialError(
            "unsupported_file_type",
            f"{filename} is not supported. Use {supported}.",
            415,
        )

    format_name, media_type = format_details
    _validate_signature(filename, suffix, raw)

    try:
        if suffix == ".pdf":
            text = _extract_pdf(raw)
        elif suffix == ".docx":
            text = _extract_docx(raw)
        elif suffix == ".pptx":
            text = _extract_pptx(raw)
        else:
            text = _extract_plain_text(raw)
    except MaterialError:
        raise
    except Exception as error:
        raise MaterialError(
            "invalid_file",
            f"{filename} is damaged or cannot be parsed.",
            422,
        ) from error

    normalized = _normalize_text(text)
    if not normalized:
        raise MaterialError(
            "no_extractable_text",
            f"{filename} contains no extractable text.",
            422,
        )
    if len(normalized) > MAX_EXTRACTED_CHARS_PER_FILE:
        raise MaterialError(
            "extracted_text_too_large",
            f"{filename} exceeds the 50000 character extracted-text limit.",
            413,
        )

    return ExtractedMaterial(
        filename=filename,
        format=format_name,
        media_type=media_type,
        content=normalized,
    )


def _safe_filename(filename: str | None) -> str:
    if not filename:
        raise MaterialError("filename_required", "Every upload needs a filename.", 422)
    normalized = filename.replace("\\", "/")
    safe_name = PurePosixPath(normalized).name.strip()
    if (
        not safe_name
        or len(safe_name) > 255
        or any(not character.isprintable() for character in safe_name)
    ):
        raise MaterialError("invalid_filename", "An upload filename is invalid.", 422)
    return safe_name


def _validate_signature(filename: str, suffix: str, raw: bytes) -> None:
    if suffix == ".pdf" and not raw.startswith(b"%PDF-"):
        raise MaterialError(
            "invalid_file_signature",
            f"{filename} does not contain a valid PDF signature.",
            422,
        )
    if suffix in {".docx", ".pptx"} and not raw.startswith(b"PK"):
        raise MaterialError(
            "invalid_file_signature",
            f"{filename} does not contain a valid Office document signature.",
            422,
        )
    if suffix in {".docx", ".pptx"}:
        _validate_archive_limits(filename, suffix, raw)


def _validate_archive_limits(filename: str, suffix: str, raw: bytes) -> None:
    try:
        with ZipFile(BytesIO(raw)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ARCHIVE_ENTRIES:
                raise MaterialError(
                    "archive_too_complex",
                    f"{filename} contains too many archive entries.",
                    422,
                )
            uncompressed_size = sum(entry.file_size for entry in entries)
            compressed_size = sum(max(entry.compress_size, 1) for entry in entries)
            if uncompressed_size > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise MaterialError(
                    "archive_too_large",
                    f"{filename} expands beyond the safe archive limit.",
                    413,
                )
            if (
                uncompressed_size > 1_000_000
                and uncompressed_size / compressed_size > MAX_ARCHIVE_COMPRESSION_RATIO
            ):
                raise MaterialError(
                    "suspicious_archive",
                    f"{filename} has an unsafe compression ratio.",
                    422,
                )
            names = {entry.filename for entry in entries}
            required_prefix = "word/" if suffix == ".docx" else "ppt/"
            if "[Content_Types].xml" not in names or not any(
                name.startswith(required_prefix) for name in names
            ):
                raise MaterialError(
                    "invalid_file_signature",
                    f"{filename} is not a valid {suffix[1:].upper()} package.",
                    422,
                )
    except BadZipFile as error:
        raise MaterialError(
            "invalid_file_signature",
            f"{filename} does not contain a valid Office document archive.",
            422,
        ) from error


def _extract_pdf(raw: bytes) -> str:
    reader = PdfReader(BytesIO(raw))
    if reader.is_encrypted and reader.decrypt("") == 0:
        raise MaterialError(
            "encrypted_file",
            "Password-protected PDF files are not supported.",
            422,
        )
    if len(reader.pages) > MAX_PDF_PAGES:
        raise MaterialError(
            "too_many_pages",
            f"PDF files may contain at most {MAX_PDF_PAGES} pages.",
            413,
        )
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_docx(raw: bytes) -> str:
    document = Document(BytesIO(raw))
    blocks = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            blocks.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(blocks)


def _extract_pptx(raw: bytes) -> str:
    presentation = Presentation(BytesIO(raw))
    blocks: list[str] = []
    for slide_number, slide in enumerate(presentation.slides, start=1):
        slide_blocks: list[str] = []
        for shape in slide.shapes:
            text = getattr(shape, "text", None)
            if isinstance(text, str) and text.strip():
                slide_blocks.append(text)
            if getattr(shape, "has_table", False):
                table: Any = shape.table
                for row in table.rows:
                    slide_blocks.append(" | ".join(cell.text for cell in row.cells))
        if slide_blocks:
            blocks.append(f"[Slide {slide_number}]\n" + "\n".join(slide_blocks))
    return "\n\n".join(blocks)


def _extract_plain_text(raw: bytes) -> str:
    if b"\x00" in raw and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise MaterialError(
            "invalid_text_file",
            "The text file appears to contain binary data.",
            422,
        )
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise MaterialError(
            "invalid_text_encoding",
            "TXT and Markdown files must use UTF-8 or UTF-16 encoding.",
            422,
        ) from error


def _normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    normalized_lines: list[str] = []
    previous_blank = False
    for line in lines:
        is_blank = not line
        if is_blank and previous_blank:
            continue
        normalized_lines.append(line)
        previous_blank = is_blank
    return "\n".join(normalized_lines).strip()
