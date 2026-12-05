# AZ4C Level 4: Tarangini Softworks HR Policy Assistant

An evidence-grounded AI-powered HR Policy Assistant built with Python, RAG, hybrid retrieval, and Streamlit.

## Project Overview

Tarangini Softworks has 1,200 employees and a 25-chapter, 100+ section employee handbook (`data/handbook.md`). This assistant answers employee questions strictly from the handbook, cites the exact supporting section (e.g., `4.1 Casual leave`), refuses unsupported or conflicting questions with `"Please ask HR"`, ignores outdated/superseded policies (Appendix A), and resists prompt injection.

## Business Problem

HR receives hundreds of repetitive questions daily about leave limits, hybrid work schedules, travel allowances, expense claims, and notice periods. Guessing or returning an outdated number can cause financial or compliance harm, so accuracy and safe refusal are critical.

## Features

- **Handbook-only answering:** Reads the handbook dynamically via `handbook_path()` and `load_handbook()` (`$HANDBOOK_PATH` or `data/handbook.md`), with zero hardcoded numbers.
- **Professional Streamlit Web UI (`app.py`):** Enterprise navy-and-teal chat interface with readiness indicator, sidebar supported topics (read dynamically from the handbook), clickable suggested questions, right-aligned employee bubbles, left-aligned assistant cards with source badges, fallback notices, empty-input checks, and Clear Chat.
- **Section-aware chunking & comparison:** Implements section-based chunking (primary), fixed-size overlapping chunking, and paragraph chunking while preserving chapter, section, optional page, and supersession metadata.
- **Hybrid retrieval:** Combines Okapi BM25 keyword precision with TF-IDF + `TruncatedSVD` (LSA) vector similarity, Appendix B abbreviation expansion, and HR synonyms.
- **Multi-part & cross-reference support:** Splits compound questions, verifies every part before answering, expands `see X.Y` cross-references, and returns the first part's section.
- **Safety guardrails & offline fallback:** Detects explicitly superseded policies, escalates unresolved conflicts, blocks prompt injections, validates numeric grounding, and falls back to grounded extraction if the LLM endpoint is unreachable.

## UI Screenshots & Visual Overview

When running `streamlit run app.py`, the interface provides:
- **Header & Status Bar:** Displays *Tarangini Softworks — HR Policy Assistant* with a live readiness pill (`Assistant Ready`, `Model Unavailable (Fallback Mode)`, or `Handbook Missing`).
- **Sidebar:** Shows the assistant overview, usage steps, a **Clear Chat** button, and an expandable **Supported Handbook Topics** list generated directly from the active handbook.
- **Chat Area:** Includes a welcome card, clickable suggested questions verified against the handbook, right-aligned employee messages, left-aligned assistant answers with distinct `Source: Section X.Y ...` badges, and clear `"Please ask HR"` fallback cards for unsupported queries.

*(Add screenshots from your local `streamlit run app.py` session to `docs/screenshots/` if desired before recording your demo video.)*

## Technology Stack

- **Language:** Python 3.10+ (tested on Python 3.15.1)
- **Web UI:** Streamlit
- **Retrieval & Vector Math:** Pure-Python Okapi BM25, `numpy`, `scikit-learn` (`TfidfVectorizer`, `TruncatedSVD`)
- **LLM Client:** Standard-library OpenAI-compatible HTTP client in [`assistant/llm.py`](assistant/llm.py) (tested locally with Ollama `llama3.2`)
- **Testing:** `pytest` & `streamlit.testing.v1.AppTest`

## Architecture

1. **Parse & Chunk ([assistant/chunking.py](assistant/chunking.py)):** `parse_handbook_sections` parses Markdown `### X.Y` sections, ignores `## Contents`, skips empty sections safely, extracts Appendix B abbreviations, and flags explicitly superseded sections (`_detect_supersession`).
2. **Retrieve ([assistant/retrieval.py](assistant/retrieval.py)):** `HybridRetriever` blends normalized BM25 (0.55) and TF-IDF/LSA vector similarity (0.45) plus title/section-ID cues, and redirects superseded queries (`search_active_or_resolve_superseded`) to active replacements.
3. **Safety & Splitting ([assistant/safety.py](assistant/safety.py)):** `strip_injection_attempt` and `sanitize_handbook_text` neutralize prompt injections; `split_question_parts` splits compound queries; `has_sufficient_retrieval_evidence`, `detect_unresolved_conflict`, and `verify_grounded_answer` gate low-evidence, conflicting, or ungrounded responses.
4. **Answer Pipeline ([assistant/qa.py](assistant/qa.py)):** Preserves `handbook_path()`, `load_handbook()`, and `answer(question)`. Expands explicit cross-references, prompts `assistant.llm.chat` inside `<handbook_evidence>` XML tags, enforces `< 800` characters, and falls back safely to `_extractive_fallback` when offline.
5. **Frontend UI ([app.py](app.py)):** Calls `from assistant.qa import answer` directly without duplicating backend logic and never exposes environment variables, API keys, or internal prompts.

## Project Structure

```text
.
├── app.py                        # Streamlit web chatbot interface
├── assistant/
│   ├── __init__.py               # Exports starter `answer` entry point
│   ├── chunking.py               # Section, fixed-size overlap, and paragraph chunkers
│   ├── llm.py                    # OpenAI-compatible chat client (env-configured)
│   ├── qa.py                     # Public `handbook_path`, `load_handbook`, `answer`
│   ├── retrieval.py              # BM25, Vector (TF-IDF+LSA), and Hybrid retrievers
│   └── safety.py                 # Injection, multi-part, conflict, and grounding checks
├── data/
│   └── generate.py               # Handbook & sample Q&A generator (outputs gitignored)
├── scripts/
│   └── run_benchmarks.py         # Chunking, retrieval, and 25-question benchmark script
├── tests/
│   ├── eval_questions.json       # 25 independent evaluation questions
│   ├── test_eval_set.py          # Pytest runner for the 25-question eval set
│   ├── test_sample.py            # Starter sample tests
│   ├── test_ui.py                # Automated Streamlit UI tests
│   └── test_unit.py              # Deterministic backend unit & edge-case tests
├── conftest.py
├── FINAL_SUBMISSION_CHECKLIST.md
├── README.md
├── RESEARCH.md
├── VIDEO_SCRIPT.md
├── requirements.txt
└── .gitignore
```

## Installation Instructions

```bash
python --version
python -m pip install -r requirements.txt
```

Optional local Ollama setup:

```bash
ollama pull llama3.2
ollama list
```

Environment variables (read by `assistant/llm.py` and `assistant/qa.py`):
- `LLM_BASE_URL` (default `http://localhost:11434/v1`)
- `LLM_MODEL` (default `llama3.2`)
- `LLM_API_KEY` (optional for local Ollama; required for hosted OpenAI/Azure endpoints)
- `HANDBOOK_PATH` (optional override path; defaults to `data/handbook.md`)

## How to Generate the Challenge Data

Generate `data/handbook.md` and `data/sample_qa.json` using the **exact email address** that received your AZ4C invitation:

```bash
python data/generate.py --me your.email@example.com
```

Both generated files are excluded from Git by `.gitignore`.

## How to Run the Chatbot UI

From the project root:

```bash
streamlit run app.py
```

Or run the Python backend directly:

```bash
python -c "from assistant import answer; print(answer('What is the casual leave policy?'))"
```

## How to Run Tests

```bash
python -m pytest tests/test_unit.py -v
python -m pytest tests/test_ui.py -v
python -m pytest tests/test_sample.py -v
python -m pytest tests/test_eval_set.py -v
python -m pytest -v
```

## Benchmark Instructions

```bash
python scripts/run_benchmarks.py
```

## Limitations

- **Local 3B model sensitivity:** Small local models such as `llama3.2` can be sensitive to subtle multi-condition phrasing compared to larger hosted models.
- **Lexical/LSA vectors:** TF-IDF + LSA keeps the assistant lightweight and offline-capable, but heavily colloquial paraphrases with few shared stems rely on the HR synonym dictionary.
- **Derived math:** The assistant quotes exact figures and percentages from the handbook instead of calculating unstated multi-step totals.

## Future Improvements

- Support optional dense neural embeddings when a dedicated embedding endpoint is available.
- Add a verified arithmetic calculator helper for derived questions (e.g., metro hotel uplift totals).

## Honest AI Usage Disclosure

ChatGPT and Antigravity were used for code assistance, debugging, research organization, and documentation, while the final implementation, UI integration, tests, and experimental measurements were reviewed, executed, and verified locally against the generated handbook and test suites.
