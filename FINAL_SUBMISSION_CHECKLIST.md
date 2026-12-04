# Final Submission Checklist – AZ4C Level 4

## 1. Starter Contract & Code Integrity
- [x] `assistant/` folder and `__init__.py` preserved (`answer` exported).
- [x] `assistant/llm.py` preserved with `chat(messages, temperature, max_tokens, timeout)`.
- [x] `assistant/qa.py` preserves `handbook_path()`, `load_handbook()`, and `answer(question)` signatures and `{"answer": str, "section": str | None}` return schema.
- [x] `tests/test_sample.py` unmodified.
- [x] `conftest.py` and `data/generate.py` unmodified.
- [x] Zero hardcoded challenge answers or personal email addresses in source code.

## 2. Implementation & Guardrails
- [x] Section-based, fixed-size overlapping, and paragraph chunking implemented in `assistant/chunking.py`.
- [x] BM25, Vector (TF-IDF + LSA), and Hybrid retrieval implemented in `assistant/retrieval.py`.
- [x] Prompt injection defense, multi-part splitting, conflict detection, evidence threshold, and numeric grounding in `assistant/safety.py`.
- [x] Deterministic offline fallback (`_extractive_fallback`) verified when LLM endpoint is unreachable.

## 3. Documentation & Deliverables
- [x] `README.md` updated with all required sections and honest ChatGPT + Antigravity AI disclosure.
- [x] `RESEARCH.md` filled with freshly measured chunking, retrieval, safety, and 25-question accuracy results.
- [x] `VIDEO_SCRIPT.md` created for a <= 5-minute screen + voice demonstration.
- [x] `requirements.txt` includes `pytest`, `numpy`, and `scikit-learn`.

## 4. Verification Before Pushing to GitHub
- [ ] Confirm `data/handbook.md` and `data/sample_qa.json` were generated with your exact AZ4C invitation email (`python data/generate.py --me <your-invitation-email>` if needed).
- [x] `python -m pytest tests/test_unit.py -v` passes.
- [x] `python -m pytest tests/test_sample.py -v` passes.
- [x] `python -m pytest tests/test_eval_set.py -v` passes.
- [x] `python -m pytest -v` passes.
- [x] `python scripts/run_benchmarks.py` passes (25/25).
- [ ] Initialize Git locally (`git init`, `git add .`, verify `git status` does NOT stage `data/handbook.md`, `data/sample_qa.json`, or `.env`), commit, and push to a public GitHub repository.
- [ ] Record your <= 5-minute demo video following `VIDEO_SCRIPT.md`, upload unlisted (YouTube / Loom / Google Drive), and submit both links via your AZ4C invitation link.
