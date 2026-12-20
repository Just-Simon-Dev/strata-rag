"""Text extraction and structure-aware chunking utilities."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java",
    ".c", ".cpp", ".h", ".cs", ".rb", ".sh", ".sql", ".yaml",
    ".yml", ".json", ".toml", ".xml", ".html", ".css",
}


@dataclass
class ChunkDraft:
    index: int
    content: str
    token_estimate: int
    heading: str | None = None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def estimate_tokens(text: str) -> int:
    # Fast approximation (~4 chars per token for English/code)
    return max(1, len(text) // 4)


def detect_source_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext in {".md", ".mdx", ".markdown"}:
        return "MD"
    if ext == ".pdf":
        return "PDF"
    if ext in CODE_EXTENSIONS:
        return "CODE"
    if filename.startswith("http://") or filename.startswith("https://"):
        return "URL"
    return "TXT"


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"## Page {idx}\n{text}")
        return "\n\n".join(pages)
    return data.decode("utf-8", errors="replace")


def _split_markdown_sections(text: str) -> list[tuple[str | None, str]]:
    """Split text on Markdown headings while keeping heading context."""
    lines = text.splitlines()
    sections: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    buffer: list[str] = []

    for line in lines:
        if re.match(r"^#{1,4}\s+", line):
            if buffer:
                sections.append((current_heading, buffer))
                buffer = []
            current_heading = line.strip("# ").strip()
            buffer.append(line)
        else:
            buffer.append(line)

    if buffer:
        sections.append((current_heading, buffer))

    return [(h, "\n".join(b).strip()) for h, b in sections if "\n".join(b).strip()]


def chunk_text(
    text: str,
    chunk_size_tokens: int = 512,
    overlap_tokens: int = 64,
    source_type: str = "TXT",
) -> list[ChunkDraft]:
    """Structure-aware chunker preserving Markdown headings and paragraph boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []

    max_chars = max(200, chunk_size_tokens * 4)
    overlap_chars = max(0, min(overlap_tokens * 4, max_chars // 2))

    sections = (
        _split_markdown_sections(cleaned)
        if source_type in {"MD", "PDF"}
        else [(None, cleaned)]
    )

    drafts: list[ChunkDraft] = []
    idx = 0

    for heading, section_text in sections:
        if len(section_text) <= max_chars:
            drafts.append(
                ChunkDraft(
                    index=idx,
                    content=section_text,
                    token_estimate=estimate_tokens(section_text),
                    heading=heading,
                )
            )
            idx += 1
            continue

        # Sliding window respecting paragraph/line breaks when possible
        start = 0
        length = len(section_text)
        while start < length:
            end = min(start + max_chars, length)
            if end < length:
                split_at = section_text.rfind("\n\n", start + max_chars // 2, end)
                if split_at == -1:
                    split_at = section_text.rfind("\n", start + max_chars // 2, end)
                if split_at == -1:
                    split_at = section_text.rfind(" ", start + max_chars // 2, end)
                if split_at != -1:
                    end = split_at

            piece = section_text[start:end].strip()
            if piece:
                drafts.append(
                    ChunkDraft(
                        index=idx,
                        content=piece,
                        token_estimate=estimate_tokens(piece),
                        heading=heading,
                    )
                )
                idx += 1

            if end >= length:
                break
            start = max(end - overlap_chars, start + 1)

    return drafts
