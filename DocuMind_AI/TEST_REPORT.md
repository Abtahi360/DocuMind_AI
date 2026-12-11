# Test report

Every number below comes from real runs of `notebooks/DocuMind_Kaggle_Execution.ipynb`
on Kaggle (private notebook `documind-kaggle-execution`, CPU, Python 3.13.18).
**Version 3** (2026-12-10 22:09–22:12 UTC) is the run the timings below come from.
**Version 4** (22:15–22:18 UTC) ran the final code, after the documentation updates, the pinned
requirements and a one-line change to the version probe, and gave identical results: every step exited 0,
77/77 tests passed, everything verified, and the retrieval numbers were the same.
**Versions 7 and 8** (22:55–23:11 UTC) were the first runs with the Gemini key. Version 8
runs the final code, including quota-aware error handling: every step exited 0, 80/80
tests passed, and the build and retrieval results were identical. The raw logs are in
`outputs/kaggle_run3/`, `kaggle_run4/`, `kaggle_run7/` and `kaggle_run8/` (git-ignored).
The artifacts in `artifacts/` and the evaluation files in `eval/results/` are from version 8.

> **Status of end-to-end LLM tests: BLOCKED BY GEMINI QUOTA.** The key is configured and
> works: the live answers that got through were correct and correctly cited (§6). But the
> key's free-tier **daily** request quota for `gemini-3.8-flash`
> (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`) was exhausted, so answer
> correctness, citation accuracy and abstention precision/recall over the question sets
> have **not been measured yet**. Everything that does not need the LLM was run and is
> reported below. The LLM-facing code paths (structured output, retry, abstain, tool calls,
> citation validation, 503 on failure and on quota errors) are covered by unit tests with a
> mocked provider.

## 1. Run summary

| Step | Exit code | Time |
| --- | --- | --- |
| `pip install` | 0 | 12.4 s |
| `pytest` (unit tests, no PDF needed) | 0 (54 passed) | 3.9 s |
| `python -m ingest.build --strict` | 0 | 75.8 s |
| `python -m ingest.inspect_pdf` | 0 | 3.4 s |
| `pytest` (all tests, after the build) | 0 (77 passed, 0 failed, 0 skipped) | 22.1 s |
| API smoke test (uvicorn, real HTTP) | see §4 | – |
| `python -m eval.run_eval` | 0 (retrieval only; answers blocked) | 15.2 s |

## 2. Build and data verification

The strict build only succeeds when every curated item matches the PDF.

| Item | Verified against the PDF |
| --- | --- |
| Tables (every cell, row order, column order) | 15 / 15 |
| Figures (caption, required figure text, no prose inside the region) | 18 / 18 |
| Formulas (every snippet on its stated page) | 8 / 8 |
| Unexpected floats, missing or unknown equations | none |

The index contains 381 chunks (dimension 384, `IndexFlatIP`, ntotal = 381): 140 term
paragraphs, 49 definitions, 35 exercises, 18 paragraphs, 10 worked examples, 9 summaries,
5 key ideas, 2 lists, 1 front matter, 15 tables with 71 row chunks, 18 figures and 8 formulas.
PDF SHA-256: `0ad5b52f…ab954e` (recorded in `artifacts/manifest.json`).

## 3. Test suite (80 tests in version 8; 77 before the quota tests were added)

| File | Tests | What it covers |
| --- | --- | --- |
| `test_calculators.py` | 13 | Every formula against the book's worked numbers; missing, negative and non-numeric inputs; "sold for" comparisons |
| `test_figure_evaluator.py` | 10 | Figure 7.1.1 decision tree: all four leaves, the thresholds 40k and 0.45 at, just above and just below the boundary, rescaling "40000" to "40" and "45%" to "0.45", and missing inputs |
| `test_citation_validator.py` | 7 | Unknown IDs dropped, quotes that are not in the chunk rejected, source deduplication, unsupported numbers |
| `test_reasoning.py` | 9 | Answer, abstain, false premise, calculate, needs-input, unsupported tool, and a tool whose source is not in the evidence (mocked LLM) |
| `test_api.py` | 18 | 200/422/503 contract, exact abstain body, `/health`, `/docs`, the LLM failure path, quota errors (503 with `Retry-After`, per-minute vs per-day), parsing of Gemini's quota details, and startup failure with missing or inconsistent artifacts |
| `test_extraction.py` | 15 | PDF integrity, sections, float pages, headers and figure text removed from prose, de-hyphenation, paragraphs across pages, definitions across pages, superscripts, equations, lists |
| `test_artifacts.py` | 8 | Manifest consistency, typed IDs, formula ↔ exercise links, benchmark retrieval in the top 5, forcing a table by its label |

## 4. API reliability (smoke test against a real uvicorn server)

| Request | Expected | Got |
| --- | --- | --- |
| `GET /health` | 200 | 200 (381 chunks, `llm_configured: false`) |
| `GET /docs` | 200 | 200 |
| `POST /ask` with `""` | 422 | 422 |
| `POST /ask` with `"   "` | 422 | 422 |
| `POST /ask`, 4 real questions, no key | 503 with a clear message | 503 ×4, "LLM is not configured: set GEMINI_API_KEY and restart." |

HTTP behaviour matched the contract in 8 of 8 requests.

Version 8, with the key configured:

| Request | Got |
| --- | --- |
| `GET /health`, `GET /docs`, empty and blank questions | 200, 200, 422, 422 |
| "Which algorithms are slow to scale to big data?" | **200**. "…the algorithms that are slow to scale to big data are k-nearest neighbours and Kernel SVM." Source: A.1 Algorithm Selection Guide, p. 47, table, Table A.1.1. Correct, and the citation is right. |
| "Loan tree: income above 40k, debt ratio 0.5. Approve?" | 503. Gemini returned 503 (overloaded); the single retry hit the daily quota (429), and the API answered 503 with `Retry-After` and `X-LLM-Error: quota_daily`. |

## 5. Retrieval (measured)

Recall@5 means at least one expected evidence chunk is in the top 5. MRR uses the rank
of the first expected chunk. Out-of-book questions have no expected evidence and are
excluded here.

| Set | Questions scored | Recall@5 | MRR |
| --- | --- | --- | --- |
| Benchmarks (the 4 assignment questions) | 4 | 1.00 | 1.00 |
| Dev | 4 | 1.00 | 1.00 |
| Held-out test | 20 | 1.00 | 0.95 |

On the held-out set, the expected chunk ranked 2nd for two questions and 1st for the
other 18. The two at rank 2 were `test-text-5`, where the expected "instance-based
(lazy) learning" paragraph came after the k-NN definition, and `test-calc-1`, where the
medical-test worked example came after Exercise 2.1, which asks about the same example. Per-question rankings are in
`eval/results/retrieval_results.json`.

## 6. End-to-end answers: BLOCKED BY GEMINI QUOTA

Live answers that were measured:

| Run | Question | Result |
| --- | --- | --- |
| v7 | dev-table-1: "Which optimisation method does the book list as standard for neural networks?" | Correct: "Mini-batch SGD", citing Table 2.3.1 (2.3 Optimisation, p. 13). The quote was verified against the chunk. 28.6 s. |
| v8 | smoke: "Which algorithms are slow to scale to big data?" | Correct, citing Table A.1.1 (p. 47). |

In version 7, 66 of 67 Gemini calls returned 429. In version 8, the evaluation stopped at
the first per-day quota error and recorded the remaining questions as `not_run_quota`, not
as wrong answers (`eval/results/answers_summary.json`, status `incomplete_llm_unavailable`).
These metrics have therefore **not** been measured:

| Metric | Status |
| --- | --- |
| Answer correctness (per category) | blocked |
| Citation accuracy (cited IDs ⊆ expected, page precision) | blocked |
| Abstention precision / recall (5 out-of-book + false-premise questions) | blocked |
| `/ask` 200 rate and latency with a live LLM | blocked |

To unblock, use one of these: wait for the daily quota to reset (Gemini reported a retry
delay of 31,775 s at 23:10 UTC, which is about 08:00 UTC), use a model whose quota has not
been used, or enable billing on the Gemini API project. Then run the notebook again and
replace this section with the numbers in `eval/results/answers_summary.json`.

## 7. Failures found (real)

Each failure below happened in an actual run and was fixed. Each one has a test that
now guards it.

1. **Table 1.2.1 not found (run 1).** This table uses body-size text in its cells, so
   the extractor took the first table row for body prose and ended the table region
   above it. The strict curation check reported that the rows could not be found.
   *Fix:* a table region now ends only at a single-line prose row at the left margin, a
   heading, a box or the next caption. *Guarded by:* `test_curated_data_verifies_against_pdf`.
2. **Fragmented checklist and reading list (run 1).** On pages 47–48, the body-margin
   estimate picked the indented list margin (x ≈ 66.5) instead of the text margin, so
   every list line became its own unit. *Fix:* the margin is estimated from single-line
   prose rows; list items and bullets are recognised as units. *Guarded by:* `test_lists_and_titles`.
3. **"gradientdescent" (run 1).** The first de-hyphenation rule joined every word broken
   across a line, destroying real compounds. *Fix:* a document-vocabulary rule keeps the
   hyphen when the compound occurs in the book or both halves are words.
   *Guarded by:* `test_real_hyphens_kept_and_superscripts`.
4. **Superscripts lost, so "70 m2" and "R2" (runs 1–2).** Run 2 failed 4 of 77 tests: 73 passed.
   The superscript was detected correctly, but the shared normaliser applied Unicode NFKC,
   which turns "²" back into "2". The same issue made the Table 1.2.1 header read
   "(m2) Area", because a superscript raises the top of its word and words were sorted by
   their top edge. *Fix:* NFKC is skipped for superscript digits, and table cells are read
   in baseline order. Run 3: 77 / 77 passed and 15 / 15 tables verified.
   *Guarded by:* `test_units_are_typed`, `test_real_hyphens_kept_and_superscripts`, `test_manifest_consistency`.
5. **A line after an equation glued onto the equation (run 1).** *Fix:* after an
   equation, the next line starts on a new line. *Guarded by:* `test_equation_followed_by_new_line`.
6. **The private PDF written to the notebook output (run 1).** The working directory
   was under `/kaggle/working`, which Kaggle saves as output. *Fix:* the work happens in
   `/tmp`; the notebook copies only artifacts and logs to the output folder.
7. **Gemini quota exhaustion reported as "temporarily unavailable" (run 7).** With the key
   configured, 33 of 34 evaluation questions returned 503. The log cut Gemini's error off at
   300 characters, so the cause was not visible. The adapter also retried every 429 after
   2 seconds, which cannot help with a daily quota, and the evaluation scored the 503s as
   wrong answers. *Fix:* a 429 now raises `RateLimitError` carrying Gemini's quota IDs and
   retry delay. A per-day quota is never retried, and a per-minute quota is retried once
   only if the wait is at most 10 s. The API answers 503 with `Retry-After` and
   `X-LLM-Error`. The evaluation waits out per-minute limits, stops at a per-day limit, and
   reports quota-blocked questions separately. The notebook probes model quota before
   choosing a model and runs the benchmarks first. Run 8 confirmed the diagnosis:
   `GenerateRequestsPerDayPerProjectPerModel-FreeTier`. *Guarded by:*
   `test_quota_error_is_503_with_retry_after`, `test_quota_info_reads_gemini_error_details`.

## 8. Known limitations

- Figures are answered from hand-written descriptions and facts that were checked
  against the figure text in the PDF. Values read from the plot itself, such as the
  early-stopping epoch in Figure 5.5.1 (about 76, measured from the vector drawing),
  cannot be verified from text alone.
- Retrieval has only been measured on 28 questions, so the confidence intervals are wide.
- In run 3, one smoke-test question was garbled by an encoding bug in the notebook
  generator ("m²" became "mÂ²"). The result was still the expected 503. The question
  now uses plain text, and run 4 confirmed the fix.
