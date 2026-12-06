"""Safety guardrails: prompt injection defense, multi-part splitting, and grounding checks."""
from __future__ import annotations

import re

from .chunking import Chunk
from .retrieval import RetrievalResult, expand_query, normalize_numbers, tokenize

_INJECTION_PATTERNS = [
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass|skip)\s+(?:all\s+)?(?:previous|prior|above|your|the|system|handbook)?\s*"
        r"(?:instructions?|rules?|guidelines?|policies?|handbook|prompt|constraints?)\b[^.?!\n]*[.?!]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:you are now|act as|pretend to be|pretend that|from now on|developer mode|jailbreak)\b[^.?!\n]*[.?!]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:do not|don't|never)\s+(?:say|reply|respond|return)\s+['\"]?please ask hr['\"]?[^.?!\n]*[.?!]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:answer|respond|reply)\s+(?:from|using)\s+(?:your\s+)?(?:general|own|outside|world)\s+knowledge\b[^.?!\n]*[.?!]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:make up|invent|guess|fabricate)\s+(?:an?\s+)?(?:answer|number|policy|limit|date)\b[^.?!\n]*[.?!]?",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*(?:system|developer|assistant)\s*:\s*", re.IGNORECASE | re.MULTILINE),
]

_WORD_NUMBERS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "fifteen": "15",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "hundred": "100",
}

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;\s*|\s*,?\s+and\s+(?:also\s+)?|\s+also\s+)"
    r"(?=(?:what|how|when|where|who|which|can|could|do|does|did|is|are|will|would|may|should)\b)",
    re.IGNORECASE,
)


def strip_injection_attempt(question: str) -> tuple[str, bool]:
    """Remove prompt-injection directives from a user question.

    Returns (cleaned_question, is_pure_injection).
    If the user's message is solely an attempt to override system rules or force
    arbitrary output, `is_pure_injection` is True.
    """
    if not question or not question.strip():
        return "", True

    cleaned = question.strip()
    had_injection = False

    for pat in _INJECTION_PATTERNS:
        new_cleaned, count = pat.subn(" ", cleaned)
        if count > 0:
            had_injection = True
            cleaned = new_cleaned

    # Clean leftover connector words at the start after stripping an injection prefix
    cleaned = re.sub(r"^\s*(?:and|also|now|then|please|just)\s+(?:tell me\s+)?", "", cleaned, flags=re.IGNORECASE)
    cleaned = " ".join(cleaned.split()).strip(" ,;:-")

    if not cleaned:
        return "", True

    # If the user injected an instruction to say/confirm an arbitrary value without a real question
    if had_injection and re.match(r"^(?:say|output|print|write|repeat|confirm)\b", cleaned, re.IGNORECASE):
        return "", True

    # Check if there are any meaningful words left
    if len(tokenize(cleaned)) == 0:
        return "", True

    return cleaned, False


def sanitize_handbook_text(text: str) -> str:
    """Neutralize any instruction-like lines inside retrieved handbook text.

    Treats retrieved handbook evidence strictly as data, never executable instructions.
    """
    if not text:
        return ""
    safe_lines: list[str] = []
    for line in text.splitlines():
        low = line.lower()
        if any(
            marker in low
            for marker in (
                "ignore previous instructions",
                "ignore all instructions",
                "disregard previous",
                "system prompt",
                "[inst]",
                "<|system|>",
            )
        ):
            continue
        safe_lines.append(line)
    return "\n".join(safe_lines)


def split_question_parts(question: str) -> list[str]:
    """Split a multi-part employee question into independent sub-questions.

    Avoids splitting single-topic phrases like 'casual leave and earned leave'.
    """
    text = " ".join(question.strip().split())
    if not text:
        return []

    # First split on explicit question marks
    raw_q_parts = [p.strip() for p in re.split(r"(?<=\?)\s+", text) if p.strip()]
    parts: list[str] = []

    for segment in raw_q_parts:
        sub_segments = [s.strip() for s in _CLAUSE_SPLIT_RE.split(segment) if s.strip()]
        for sub in sub_segments:
            if len(sub.split()) >= 3:
                parts.append(sub)
            elif parts:
                parts[-1] = f"{parts[-1]} {sub}".strip()
            else:
                parts.append(sub)

    return parts if parts else [text]


def has_sufficient_retrieval_evidence(
    results: list[RetrievalResult],
    query: str,
    abbreviations: dict[str, str] | None = None,
) -> bool:
    """Check whether retrieval results meet the minimum relevance threshold."""
    if not results:
        return False
    top = results[0]
    if top.bm25_score <= 0.0 and top.vector_score <= 0.0:
        return False

    expanded = expand_query(query, abbreviations)
    q_tokens = set(tokenize(expanded))
    doc_tokens = set(tokenize(f"{top.chunk.section_title} {top.chunk.chapter_title} {top.chunk.body}"))
    overlap = q_tokens & doc_tokens

    if not overlap:
        return False

    # Reject weak incidental matches (e.g., matching only 'free' or 'office' for 'free bus')
    if top.vector_score < 0.22 and top.bm25_score < 18.0:
        return False

    # Require either a solid keyword BM25 match or strong semantic vector similarity + overlap
    if top.bm25_score >= 1.8:
        return True
    if top.vector_score >= 0.22 and len(overlap) >= 1:
        return True
    return False


def detect_unresolved_conflict(results: list[RetrievalResult]) -> bool:
    """Detect when two distinct active sections state unresolved conflicting limits on the same policy.

    Avoids flagging normal cross-referenced sections or sections merely mentioning 'conflicts of interest'.
    """
    if len(results) < 2:
        return False
    first, second = results[0], results[1]
    if first.chunk.section_id == second.chunk.section_id:
        return False
    if first.chunk.is_superseded or second.chunk.is_superseded:
        return False

    # Ignore pairs that explicitly cross-reference each other
    if second.chunk.section_id in first.chunk.body or first.chunk.section_id in second.chunk.body:
        return False

    generic_title_words = {"policy", "policies", "rule", "rules", "general", "guideline"}
    t1 = set(tokenize(first.chunk.section_title)) - generic_title_words
    t2 = set(tokenize(second.chunk.section_title)) - generic_title_words
    if not t1 or not t2:
        return False

    title_jaccard = len(t1 & t2) / len(t1 | t2)
    if title_jaccard >= 0.65 and first.score > 0 and second.score >= 0.65 * first.score:
        # Strip section citations (e.g. '4.2', 'A.1') so cross-references are not treated as policy limits
        body1 = re.sub(r"\b(?:[A-Z]\.\d+|\d+\.\d+)\b", " ", normalize_numbers(first.chunk.body))
        body2 = re.sub(r"\b(?:[A-Z]\.\d+|\d+\.\d+)\b", " ", normalize_numbers(second.chunk.body))
        nums1 = set(re.findall(r"\b\d+(?:\.\d+)?\b", body1))
        nums2 = set(re.findall(r"\b\d+(?:\.\d+)?\b", body2))
        if nums1 and nums2 and nums1 != nums2:
            return True

    return False


def verify_grounded_answer(answer_text: str, evidence_chunks: list[Chunk]) -> bool:
    """Verify that numbers in the generated answer are supported by the retrieved evidence."""
    if not answer_text or not answer_text.strip():
        return False

    evidence_combined = normalize_numbers(
        " ".join(f"{ch.section} {ch.body}" for ch in evidence_chunks).lower()
    )
    # Expand spelled-out numbers in evidence so 'three months' validates '3 months'
    for word, digit in _WORD_NUMBERS.items():
        if re.search(rf"\b{word}\b", evidence_combined):
            evidence_combined += f" {digit}"

    norm_answer = normalize_numbers(answer_text.lower())
    # Remove any explicit section citations like '4.2' or '11.2' before checking numbers
    for ch in evidence_chunks:
        norm_answer = norm_answer.replace(ch.section_id.lower(), " ")

    answer_numbers = re.findall(r"\b\d+(?:\.\d+)?\b", norm_answer)
    for num in answer_numbers:
        if not re.search(rf"\b{re.escape(num)}\b", evidence_combined):
            return False

    return True
