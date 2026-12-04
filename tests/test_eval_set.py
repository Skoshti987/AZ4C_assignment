"""Independent 25-question evaluation tests covering all required edge cases."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from assistant import answer
from assistant.qa import load_handbook

EVAL_FILE = Path(__file__).resolve().parent / "eval_questions.json"


def _simple(text: str) -> str:
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def _is_default_generated_handbook() -> bool:
    """Check whether the active handbook matches the numbers in eval_questions.json."""
    try:
        hb = load_handbook()
    except FileNotFoundError:
        return False
    return (
        "21 days of earned leave" in hb
        and "₹500 per night" in hb
        and "₹1,200 per month" in hb
        and "26 weeks of paid maternity" in hb
    )


@pytest.mark.parametrize(
    "item",
    json.loads(EVAL_FILE.read_text(encoding="utf-8")),
    ids=lambda x: f"{x['id']}-{x['category']}",
)
def test_eval_question(item):
    got = answer(item["question"])
    assert set(got) == {"answer", "section"}
    assert len(got["answer"]) < 800

    if item["section"] is None:
        assert got["section"] is None
        assert "ask hr" in _simple(got["answer"])
        return

    number = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(got["section"] or ""))
    assert number and number.group(1) == item["section"], f"section {got['section']!r}, want {item['section']}"

    if _is_default_generated_handbook():
        for fact in item["must_include"]:
            assert re.search(rf"\b{re.escape(fact)}\b", _simple(got["answer"])), (
                f"{fact!r} not in {got['answer']!r}"
            )
