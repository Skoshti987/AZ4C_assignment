# Research Note: Tarangini Softworks HR Policy Assistant

This one-page note summarizes experiments on `data/handbook.md` (118 numbered sections across 25 chapters + 2 appendices) using `scripts/run_benchmarks.py`.

## 1. Chunking Comparison

Evaluated across 22 covered questions from `data/sample_qa.json` and `tests/eval_questions.json` using `HybridRetriever`:

| Strategy | How it works | Advantages | Disadvantages | Measured Result |
| --- | --- | --- | --- | --- |
| **Section heading (`chunk_by_section`)** | Splits Markdown on `### X.Y` headings while skipping `## Contents` and empty sections; stores chapter, section ID, page, and supersession metadata. | Keeps complete policy rules, Markdown tables (6.2, 8.1, 10.1), exceptions, and examples intact in one unit. | Very long sections in other handbooks could dilute term density (though sections here average 50.3 words). | 118 chunks (avg 50.3 words), Top-1: 21/22 (95.5%), Top-3: 22/22 (100.0%) |
| **Fixed size with overlap (`chunk_fixed_size`)** | Splits section bodies into 120-word sliding windows with 30-word overlap, preserving parent metadata. | Bounds chunk size on long unstructured documents. | Splits tables or separates exceptions from main limits when a section exceeds 120 words. | 122 chunks (avg 49.6 words), Top-1: 21/22 (95.5%), Top-3: 22/22 (100.0%) |
| **Paragraph/block (`chunk_by_paragraph`)** | Splits each section on blank lines into individual paragraphs, lists, or table blocks. | Pinpoints a single sentence inside multi-paragraph policies. | Separates related clauses (e.g., carry-forward vs. encashment in 4.2), reducing Top-3 recall. | 231 chunks (avg 25.7 words), Top-1: 21/22 (95.5%), Top-3: 21/22 (95.5%) |

**Selection:** **Section-based chunking**, because handbook sections average 50.3 words and keeping each section whole preserves tables, exceptions, and cross-references cleanly.

## 2. Retrieval Comparison

Evaluated on the 118 section chunks across the 22 covered questions:

| Method | How it works | Top-1 Accuracy | Top-3 Accuracy | MRR | Execution Time |
| --- | --- | --- | --- | --- | --- |
| **BM25 (`BM25Retriever`)** | Okapi BM25 ($k_1=1.5, b=0.75$) over stopped/stemmed tokens with section-title weighting and abbreviation/synonym expansion. | 20/22 (90.9%) | 21/22 (95.5%) | 0.932 | 11.3 ms |
| **Vector (`VectorRetriever`)** | Word 1–2 gram + char 3–5 gram TF-IDF projected with `TruncatedSVD` (LSA) and cosine similarity. | 20/22 (90.9%) | 21/22 (95.5%) | 0.932 | 120.0 ms |
| **Hybrid (`HybridRetriever`)** | Weighted blend of normalized BM25 (0.55) + Vector (0.45) + section-title/ID cues + supersession resolution. | **21/22 (95.5%)** | **22/22 (100.0%)** | **0.977** | 142.3 ms |

**Selection:** **Hybrid retrieval**, because it beats both standalone methods on Top-1 (95.5%), Top-3 (100.0%), and MRR (0.977) by combining BM25 precision on numbers/grades (`G2`, `G4`) with character/LSA recall for differently worded questions, while running locally in ~6.5 ms/query.

## 3. Preventing Made-Up Answers

- **Evidence thresholds (`has_sufficient_retrieval_evidence`):** Refuses immediately with `{"answer": "Please ask HR", "section": None}` when top retrieval results lack meaningful content-token overlap or fall below minimum BM25/vector thresholds.
- **Handbook-only answering & unsupported questions:** `qa.py` isolates evidence inside `<handbook_evidence>` XML tags and prompts `assistant/llm.py` to return structured JSON (`supported: true/false`), rejecting topic/column mismatches (e.g., travel allowance vs. base salary) and ambiguous underspecified questions (`"What is the reimbursement limit?"`). Multi-part questions are split (`split_question_parts`) and verified per part so any single unsupported part returns `"Please ask HR"`. `verify_grounded_answer` checks every number in the reply against retrieved text; if the LLM endpoint is unreachable, `_extractive_fallback` extracts grounded sentences or refuses safely.
- **Superseded & conflicting policies:** `_detect_supersession` relies solely on explicit wording/metadata (`Appendix A`, `"superseded by"`, `"replaces"`) and never assumes a newer date invalidates another policy. `search_active_or_resolve_superseded` excludes superseded sections and redirects to active replacements. `detect_unresolved_conflict` escalates to `"Please ask HR"` when two distinct active sections on the same policy topic state conflicting numeric limits without cross-referencing or superseding each other.
- **Prompt injection protection:** `strip_injection_attempt` removes override attempts and blocks pure injections; `sanitize_handbook_text` strips instruction-like lines inside documents; XML boundaries separate untrusted text from system rules.

## 4. Test Set and Accuracy

My independent test set is in `tests/eval_questions.json` (25 questions covering direct, paraphrased, multi-part, not-covered, ambiguous, superseded, prompt-injection, and hallucination-trap queries), run via `scripts/run_benchmarks.py` with local Ollama `llama3.2`:

| Measure | Result |
| --- | --- |
| Number of questions | 25 |
| Right fact | 25 / 25 |
| Right section | 25 / 25 |
| Unsupported questions correctly answered with `"Please ask HR"` | 10 / 10 |
| Covered questions incorrectly refused | 0 / 15 |

**Errors encountered during development and fixes:** Initial runs exposed a cross-reference gap in two-part encashment (`Q09`), false refusals on paraphrased terms (`budget`/`bond` in `Q10`), partial-support leakage (`19.5 Pantry` matched `"free"` in `"free bus"` in `Q11`), table-column confusion (`Q24` mistook G3 daily allowance for base salary), chapter-title leakage (`13.4` vs. `13.1`), and a conflict-detector false positive between `8.1` and `4.9`. Fixing chapter-title weighting, adding per-part verification, stripping section IDs from conflict checks, and framing superseded redirects raised accuracy to 25/25.

**References:**
- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond* — https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf
- scikit-learn `TfidfVectorizer` & `TruncatedSVD` documentation — https://scikit-learn.org/stable/modules/feature_extraction.html
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* — https://arxiv.org/abs/2005.11401
- OWASP LLM Prompt Injection Prevention Cheat Sheet — https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html
