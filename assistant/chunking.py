"""Handbook parsing and chunking strategies.

Provides three chunking approaches for comparison and retrieval:
1. Section-based chunking (primary): keeps each numbered policy section intact.
2. Fixed-size word chunking with configurable overlap.
3. Paragraph-based chunking: splits sections into paragraph/table blocks.

All chunkers preserve chapter, section, optional page, and supersession metadata.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Matches chapter headings such as "## 4. Kinds of leave" or "## Appendix A: Superseded policies ..."
_CHAPTER_RE = re.compile(
    r"^##\s+(?:(?P<num>\d+)\.\s+(?P<title>.+)|Appendix\s+(?P<app>[A-Z])\s*:\s*(?P<app_title>.+)|(?P<plain>.+))\s*$"
)
# Matches section headings such as "### 4.2 Earned leave" or "### A.1 Work from home policy 2023 (superseded by 5.1)"
_SECTION_RE = re.compile(r"^###\s+(?P<sid>[A-Z]\.\d+|\d+\.\d+)\s+(?P<stitle>.+?)\s*$")
# Matches optional page markers if present in a handbook
_PAGE_RE = re.compile(r"^(?:<!--\s*page\s+(\d+)\s*-->|page\s+(\d+))\s*$", re.IGNORECASE)
# Matches explicit supersession references
_SUPERSEDED_BY_RE = re.compile(
    r"\b(?:superseded|replaced)\s+by\s+(?:section\s+)?([A-Z]\.\d+|\d+\.\d+)\b",
    re.IGNORECASE,
)
_REPLACES_REF_RE = re.compile(
    r"\breplaces\b[^.\n]*?\b(?:Appendix\s+)?([A-Z]\.\d+|\d+\.\d+)\b",
    re.IGNORECASE,
)
_ABBREV_RE = re.compile(r"^-\s*([A-Z][A-Z0-9&/]{1,10})\s*:\s*([^.(]+)")


@dataclass
class Chunk:
    """A single indexed piece of the handbook along with its source metadata."""

    chunk_id: str
    chapter_num: str
    chapter_title: str
    section_id: str
    section_title: str
    section: str
    text: str
    body: str
    page: int | None = None
    is_superseded: bool = False
    superseded_by: str | None = None
    word_count: int = 0


def _detect_supersession(
    chapter_title: str,
    chapter_intro: str,
    section_title: str,
    body: str,
) -> tuple[bool, str | None]:
    """Detect whether a section is explicitly marked as superseded in the handbook.

    Never infers supersession from dates alone; requires explicit wording or metadata.
    """
    combined_meta = f"{chapter_title}\n{chapter_intro}\n{section_title}".lower()
    body_lower = body.lower()

    match = _SUPERSEDED_BY_RE.search(f"{section_title}\n{body}")
    superseded_by = match.group(1).upper() if match else None

    explicit_markers = (
        "superseded",
        "no longer in force",
        "do not use them for any decision",
        "must not be used",
        "kept only for reference",
        "for reference only",
    )
    is_superseded = bool(superseded_by) or any(m in combined_meta for m in explicit_markers)
    if not is_superseded and (
        "this policy is superseded" in body_lower
        or "no longer in force" in body_lower
        or "this policy ended on" in body_lower
    ):
        is_superseded = True

    return is_superseded, superseded_by


def _extract_abbreviations(body: str) -> dict[str, str]:
    """Extract abbreviation definitions from bullet lists such as '- CL: casual leave (4.1).'."""
    abbrevs: dict[str, str] = {}
    for line in body.splitlines():
        m = _ABBREV_RE.match(line.strip())
        if m:
            short = m.group(1).strip().lower()
            meaning = m.group(2).strip().rstrip(".,;").lower()
            if short and meaning:
                abbrevs[short] = meaning
    return abbrevs


def parse_handbook_sections(markdown_text: str) -> tuple[list[Chunk], dict[str, str]]:
    """Parse handbook Markdown into section-level Chunks and extracted abbreviations.

    Safely skips empty or malformed sections and ignores the Table of Contents.
    """
    if not markdown_text or not markdown_text.strip():
        return [], {}

    sections: list[Chunk] = []
    abbreviations: dict[str, str] = {}
    reverse_replacements: dict[str, str] = {}

    current_chapter_num = "0"
    current_chapter_title = "General"
    current_chapter_intro_lines: list[str] = []
    current_chapter_has_sections = False
    in_contents = False

    current_sid: str | None = None
    current_stitle: str | None = None
    current_body_lines: list[str] = []
    current_page: int | None = None
    section_start_page: int | None = None

    def flush_orphan_chapter() -> None:
        """If a malformed chapter has body text but zero ### sections, emit a fallback chunk."""
        if current_chapter_has_sections or in_contents:
            return
        intro_body = "\n".join(current_chapter_intro_lines).strip()
        if not intro_body or current_chapter_num == "0":
            return
        sid = f"{current_chapter_num}.0"
        is_sup, sup_by = _detect_supersession(current_chapter_title, intro_body, current_chapter_title, intro_body)
        section_label = f"{sid} {current_chapter_title}"
        sections.append(
            Chunk(
                chunk_id=f"sec:{sid}",
                chapter_num=current_chapter_num,
                chapter_title=current_chapter_title,
                section_id=sid,
                section_title=current_chapter_title,
                section=section_label,
                text=f"{current_chapter_title} | {section_label}\n\n{intro_body}",
                body=intro_body,
                page=current_page,
                is_superseded=is_sup,
                superseded_by=sup_by,
                word_count=len(intro_body.split()),
            )
        )

    def flush_section() -> None:
        nonlocal current_sid, current_stitle, current_body_lines, current_chapter_has_sections
        if current_sid is None or current_stitle is None:
            current_body_lines = []
            return
        body = "\n".join(current_body_lines).strip()
        if not body:
            # Skip empty sections safely
            current_sid = None
            current_stitle = None
            current_body_lines = []
            return
        current_chapter_has_sections = True

        chapter_intro = "\n".join(current_chapter_intro_lines).strip()
        is_superseded, superseded_by = _detect_supersession(
            current_chapter_title, chapter_intro, current_stitle, body
        )

        # Record if this active section explicitly states it replaces another section
        if not is_superseded:
            for m in _REPLACES_REF_RE.finditer(body):
                old_ref = m.group(1).upper()
                if old_ref != current_sid:
                    reverse_replacements[old_ref] = current_sid

        if "abbreviation" in current_stitle.lower() or "abbreviation" in current_chapter_title.lower():
            abbreviations.update(_extract_abbreviations(body))

        section_label = f"{current_sid} {current_stitle}"
        full_text = f"{current_chapter_title} | {section_label}\n\n{body}"
        sections.append(
            Chunk(
                chunk_id=f"sec:{current_sid}",
                chapter_num=current_chapter_num,
                chapter_title=current_chapter_title,
                section_id=current_sid,
                section_title=current_stitle,
                section=section_label,
                text=full_text,
                body=body,
                page=section_start_page,
                is_superseded=is_superseded,
                superseded_by=superseded_by,
                word_count=len(body.split()),
            )
        )
        current_sid = None
        current_stitle = None
        current_body_lines = []

    for raw_line in markdown_text.splitlines():
        # Handle form feed page breaks if present
        if "\f" in raw_line:
            current_page = (current_page or 1) + raw_line.count("\f")
            raw_line = raw_line.replace("\f", "")

        stripped = raw_line.strip()
        page_match = _PAGE_RE.match(stripped)
        if page_match:
            page_num = page_match.group(1) or page_match.group(2)
            current_page = int(page_num)
            if current_sid is not None and (
                section_start_page is None or not any(line.strip() for line in current_body_lines)
            ):
                section_start_page = current_page
            continue

        # Skip top-level H1 title
        if stripped.startswith("# ") and not stripped.startswith("## "):
            continue

        chap_match = _CHAPTER_RE.match(stripped)
        if chap_match:
            flush_section()
            flush_orphan_chapter()
            current_chapter_intro_lines = []
            current_chapter_has_sections = False
            if chap_match.group("num"):
                current_chapter_num = chap_match.group("num")
                current_chapter_title = chap_match.group("title").strip()
                in_contents = False
            elif chap_match.group("app"):
                current_chapter_num = chap_match.group("app").upper()
                current_chapter_title = f"Appendix {current_chapter_num}: {chap_match.group('app_title').strip()}"
                in_contents = False
            else:
                plain_title = (chap_match.group("plain") or "").strip()
                in_contents = plain_title.lower() == "contents"
                current_chapter_num = "0"
                current_chapter_title = plain_title or "General"
            continue

        if in_contents:
            continue

        sec_match = _SECTION_RE.match(stripped)
        if sec_match:
            flush_section()
            current_sid = sec_match.group("sid").upper()
            current_stitle = sec_match.group("stitle").strip()
            section_start_page = current_page
            continue

        if current_sid is not None:
            current_body_lines.append(raw_line)
        else:
            current_chapter_intro_lines.append(raw_line)

    flush_section()
    flush_orphan_chapter()

    # Backfill superseded_by from explicit "replaces <old_sid>" mentions in current sections
    for chunk in sections:
        if chunk.section_id in reverse_replacements:
            chunk.is_superseded = True
            if not chunk.superseded_by:
                chunk.superseded_by = reverse_replacements[chunk.section_id]

    return sections, abbreviations


def chunk_by_section(markdown_text: str) -> list[Chunk]:
    """Chunk the handbook by numbered section headings (primary strategy)."""
    sections, _ = parse_handbook_sections(markdown_text)
    return sections


def chunk_fixed_size(
    markdown_text: str,
    chunk_size: int = 120,
    overlap: int = 30,
) -> list[Chunk]:
    """Split each section into fixed-size word windows with configurable overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    sections, _ = parse_handbook_sections(markdown_text)
    chunks: list[Chunk] = []
    step = chunk_size - overlap

    for sec in sections:
        words = sec.body.split()
        if not words:
            continue
        if len(words) <= chunk_size:
            chunks.append(
                Chunk(
                    chunk_id=f"fixed:{sec.section_id}:0",
                    chapter_num=sec.chapter_num,
                    chapter_title=sec.chapter_title,
                    section_id=sec.section_id,
                    section_title=sec.section_title,
                    section=sec.section,
                    text=sec.text,
                    body=sec.body,
                    page=sec.page,
                    is_superseded=sec.is_superseded,
                    superseded_by=sec.superseded_by,
                    word_count=len(words),
                )
            )
            continue

        idx = 0
        part_num = 0
        while idx < len(words):
            window = words[idx : idx + chunk_size]
            body_part = " ".join(window)
            chunks.append(
                Chunk(
                    chunk_id=f"fixed:{sec.section_id}:{part_num}",
                    chapter_num=sec.chapter_num,
                    chapter_title=sec.chapter_title,
                    section_id=sec.section_id,
                    section_title=sec.section_title,
                    section=sec.section,
                    text=f"{sec.chapter_title} | {sec.section}\n\n{body_part}",
                    body=body_part,
                    page=sec.page,
                    is_superseded=sec.is_superseded,
                    superseded_by=sec.superseded_by,
                    word_count=len(window),
                )
            )
            if idx + chunk_size >= len(words):
                break
            idx += step
            part_num += 1

    return chunks


def chunk_by_paragraph(markdown_text: str) -> list[Chunk]:
    """Split each section into paragraph/table blocks while preserving section metadata."""
    sections, _ = parse_handbook_sections(markdown_text)
    chunks: list[Chunk] = []

    for sec in sections:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", sec.body) if b.strip()]
        for i, block in enumerate(blocks):
            chunks.append(
                Chunk(
                    chunk_id=f"para:{sec.section_id}:{i}",
                    chapter_num=sec.chapter_num,
                    chapter_title=sec.chapter_title,
                    section_id=sec.section_id,
                    section_title=sec.section_title,
                    section=sec.section,
                    text=f"{sec.chapter_title} | {sec.section}\n\n{block}",
                    body=block,
                    page=sec.page,
                    is_superseded=sec.is_superseded,
                    superseded_by=sec.superseded_by,
                    word_count=len(block.split()),
                )
            )

    return chunks
