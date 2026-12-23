"""Partial Markdown note editing utilities (#3: append_to_note & update_section)."""

from __future__ import annotations

import re

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _normalize_heading(raw: str) -> str:
    return raw.strip().lstrip("#").strip().lower()


def _find_section_span(lines: list[str], target_heading: str) -> tuple[int, int, int] | None:
    """Locate (heading_line_idx, section_end_idx, heading_level) for target_heading.

    A section spans from its heading line until the next heading of equal or shallower level
    (fewer or equal '#' characters), or EOF.
    """
    norm_target = _normalize_heading(target_heading)
    if not norm_target:
        return None

    start_idx: int | None = None
    level = 2

    for idx, line in enumerate(lines):
        m = HEADING_RE.match(line)
        if not m:
            continue
        h_level = len(m.group(1))
        h_text = _normalize_heading(m.group(2))
        if start_idx is None:
            if h_text == norm_target:
                start_idx = idx
                level = h_level
        else:
            if h_level <= level:
                return start_idx, idx, level

    if start_idx is not None:
        return start_idx, len(lines), level
    return None


def _format_heading_line(heading: str, default_level: int = 2) -> str:
    stripped = heading.strip()
    if HEADING_RE.match(stripped):
        return stripped
    hashes = "#" * max(1, min(default_level, 6))
    return f"{hashes} {stripped}"


def append_to_markdown_section(
    existing_text: str,
    section: str,
    text_to_append: str,
    default_title: str | None = None,
) -> str:
    """Append text to a specific Markdown heading section (creating it if missing)."""
    addition = text_to_append.strip()
    if not addition:
        return existing_text

    base = existing_text.rstrip()
    if not base:
        title_block = f"# {default_title}\n\n" if default_title else ""
        h_line = _format_heading_line(section, default_level=2)
        return f"{title_block}{h_line}\n{addition}\n"

    lines = base.splitlines()
    span = _find_section_span(lines, section)
    if span is None:
        h_line = _format_heading_line(section, default_level=2)
        return f"{base}\n\n{h_line}\n{addition}\n"

    _, end_idx, _ = span
    # Trim trailing blank lines inside the target section before appending
    insert_at = end_idx
    while insert_at > span[0] + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1

    before = lines[:insert_at]
    after = lines[end_idx:]
    rebuilt = before + ["", addition]
    if after:
        rebuilt.append("")
        rebuilt.extend(after)
    return "\n".join(rebuilt).rstrip() + "\n"


def update_markdown_section(
    existing_text: str,
    heading: str,
    new_content: str,
    default_title: str | None = None,
) -> str:
    """Replace the body under a Markdown heading (or create the section if missing)."""
    body = new_content.strip()
    base = existing_text.rstrip()

    if not base:
        title_block = f"# {default_title}\n\n" if default_title else ""
        if HEADING_RE.match(body.splitlines()[0] if body else ""):
            return f"{title_block}{body}\n"
        h_line = _format_heading_line(heading, default_level=2)
        return f"{title_block}{h_line}\n{body}\n" if body else f"{title_block}{h_line}\n"

    lines = base.splitlines()
    span = _find_section_span(lines, heading)
    if span is None:
        h_line = _format_heading_line(heading, default_level=2)
        return f"{base}\n\n{h_line}\n{body}\n" if body else f"{base}\n\n{h_line}\n"

    start_idx, end_idx, level = span
    first_body_line = body.splitlines()[0] if body else ""
    if HEADING_RE.match(first_body_line) and _normalize_heading(first_body_line) == _normalize_heading(heading):
        replacement_lines = body.splitlines()
    else:
        h_line = lines[start_idx] if HEADING_RE.match(lines[start_idx]) else _format_heading_line(heading, level)
        replacement_lines = [h_line] + (body.splitlines() if body else [])

    after = lines[end_idx:]
    rebuilt = lines[:start_idx] + replacement_lines
    if after:
        rebuilt.append("")
        rebuilt.extend(after)
    return "\n".join(rebuilt).rstrip() + "\n"
