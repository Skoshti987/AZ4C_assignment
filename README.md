# AZ4C Level 4: Tarangini Softworks HR Policy Assistant

An evidence-grounded AI-powered HR Policy Assistant built with Python, RAG, hybrid retrieval, and a modern Streamlit web interface.

## Project Overview

Tarangini Softworks has 1,200 employees and a 25-chapter, 100+ section employee handbook (`data/handbook.md`). This assistant answers employee questions strictly from the handbook, cites the exact supporting policy section (for example, `4.1 Casual leave`), refuses unsupported, conflicting, or ambiguous questions with `"Please ask HR"`, ignores outdated policies in Appendix A, and blocks prompt injection.

## Main Features

- **Modern SaaS Web UI (`app.py`):** Clean Linear/Notion/Stripe-inspired white-and-navy interface with teal accents, top navigation bar, readiness status pill, hero welcome section, 2×2 clickable suggested question cards verified against the handbook, responsive desktop/tablet/mobile layout, and a collapsible sidebar.
- **Grounded Answering (`assistant/qa.py`):** Calls `handbook_path()` and `load_handbook()` dynamically with zero hardcoded handbook answers.
- **Section-Aware Chunking (`assistant/chunking.py`):** Supports section-based chunking (primary), fixed-size overlapping chunking, and paragraph chunking while preserving chapter, section, optional page, and supersession metadata.
- **Hybrid Retrieval (`assistant/retrieval.py`):** Combines Okapi BM25 keyword precision with TF-IDF + `TruncatedSVD` (LSA) semantic vector similarity, Appendix B abbreviation expansion, and HR synonyms.
- **Safety & Guardrails (`assistant/safety.py`):** Strips prompt-injection overrides, splits and verifies multi-part questions per part, detects unresolved policy conflicts, verifies numeric grounding, and falls back safely when the LLM endpoint is offline.
- **High Performance:** Caches handbook parsing and the retrieval index via `@st.cache_resource`, caches model reachability checks via `@st.cache_data(ttl=20)`, memoizes repeated answers (`_ANSWER_CACHE`), fast-exits off-topic queries before calling the LLM, and offers an optional **⚡ Fast Mode (~10ms)** toggle in the sidebar.

## Technology Stack

- **Language:** Python 3.10+ (tested on Python 3.15.1)
- **Web UI:** Streamlit
- **Retrieval & Vectors:** Pure-Python Okapi BM25, `numpy`, `scikit-learn` (`TfidfVectorizer`, `TruncatedSVD`)
- **LLM Client:** Standard-library OpenAI-compatible HTTP client in [`assistant/llm.py`](assistant/llm.py) (tested locally with Ollama `llama3.2`)
- **Testing:** `pytest` and `streamlit.testing.v1.AppTest`

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml               # Enforces crisp light corporate theme
├── app.py                        # Modern Streamlit web application
├── assistant/
│   ├── __init__.py               # Exports public `answer` entry point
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

## Installation Instructions (Windows)

### 1. Open Project Folder & Create Virtual Environment
```powershell
cd "D:\AZ4C assignment"
python --version
python -m venv venv
```

### 2. Activate Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

### 3. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### 4. Generate Handbook Data (If `data/handbook.md` is not already present)
Use the **exact email address** that received your AZ4C invitation:
```powershell
python data/generate.py --me your.email@example.com
```

### 5. Optional Ollama Setup (Local AI Model)
```powershell
ollama pull llama3.2
ollama list
```
Environment variables used by `assistant/llm.py` and `assistant/qa.py` (never commit keys or `.env` files):
- `LLM_BASE_URL` (default `http://localhost:11434/v1`)
- `LLM_MODEL` (default `llama3.2`)
- `LLM_API_KEY` (not needed for local Ollama; set for Azure OpenAI / hosted endpoints)
- `HANDBOOK_PATH` (optional override path; defaults to `data/handbook.md`)

## How to Start the Website

```powershell
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

## How to Run Tests

```powershell
# Fast UI and unit tests (~9 seconds)
python -m pytest tests/test_ui.py tests/test_unit.py -v

# Starter sample tests
python -m pytest tests/test_sample.py -v

# 25-question evaluation tests
python -m pytest tests/test_eval_set.py -v

# Complete test suite (all 50 tests)
python -m pytest -v
```

To run the chunking, retrieval, and 25-question benchmark script:
```powershell
python scripts/run_benchmarks.py
```

## Screenshots

*Screenshots are not yet captured. Add screenshots from your local `streamlit run app.py` session in `docs/screenshots/` and link them below:*

- **Landing & Hero View:** `[Placeholder: docs/screenshots/home_hero.png]` — Top navigation bar, status pill, *"Your HR Questions. Clear Answers."* hero card, 2×2 suggested question cards, and collapsible Policy Categories sidebar.
- **Grounded Answer with Source Badge:** `[Placeholder: docs/screenshots/grounded_answer.png]` — Right-aligned employee message and left-aligned assistant card displaying `Source: Section 4.1 Casual leave`.
- **Safe Fallback View:** `[Placeholder: docs/screenshots/ask_hr_fallback.png]` — Unsupported query returning `"Please ask HR"` without fabricated sources.

## Limitations & Future Improvements

- **Local 3B model latency:** Running `llama3.2` on a laptop CPU takes ~5–6 seconds per uncached LLM call (toggle **Fast Mode** in the sidebar for instant ~10 ms grounded extraction, or use a hosted OpenAI/Azure endpoint).
- **Lexical/LSA vectors:** TF-IDF + LSA avoids large external embedding downloads; adding optional neural embeddings would further improve recall on heavily colloquial paraphrases.
- **Derived math:** Exact handbook figures and percentages are quoted verbatim rather than computed with an external calculator tool.

## Honest AI Usage Disclosure

ChatGPT and Antigravity were used for code assistance, UI refinement, debugging, research organization, and documentation, while the final implementation, tests, performance measurements, and results were reviewed and verified locally against the generated handbook and test suites.
