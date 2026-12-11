# DocuMind AI

A FastAPI service that answers questions about one reference book, *Machine Learning
Essentials* (48 pages). Every answer is grounded in the book and cites the section,
page, type and label of its evidence. When the book does not contain the answer, the
service abstains with a fixed response.

Illustrative request and response shape (the exact answer wording comes from the service):

```json
POST /ask   {"question": "Using the decision tree in Figure 7.1.1, what happens to an applicant with income 30k, no guarantor?"}

200 OK
{
  "answer": "The applicant is rejected: income 30 is not above 40, and without a guarantor the tree reaches Reject.",
  "sources": [
    {"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}
  ]
}
```

The abstain response is always exactly:

```json
{"answer": "The reference book does not contain enough information to answer this question.", "sources": []}
```

For the design and the reasons behind it, see [ARCHITECTURE.md](ARCHITECTURE.md).
For measured results and documented failures, see [TEST_REPORT.md](TEST_REPORT.md).
For how AI tools were used, see [AI_USAGE.md](AI_USAGE.md).

## How it works (short version)

1. **Offline build** (`python -m ingest.build`). The PDF is parsed with PyMuPDF into
   typed units (paragraphs, definitions, worked examples, key ideas, summaries,
   exercises). Running headers and page numbers are removed, words split across lines
   are rejoined, and equations are tagged. The 15 tables, 18 figures and 8 formulas
   are transcribed by hand into `data/curated/`. The build checks every curated item
   against the PDF: each table cell, each piece of figure text and each formula snippet.
   With `--strict`, the build fails if any item does not match. The chunks are then
   embedded with `BAAI/bge-small-en-v1.5` into a FAISS `IndexFlatIP` index.
2. **Retrieval.** Dense search (top 20) and BM25 (top 20) are fused with Reciprocal
   Rank Fusion (k = 60) to give 8 chunks. A question that names "Table 7.3.1" or
   "Figure 7.1.1" always gets that item. Linked chunks are added after the top 8:
   a formula with its worked example, or a table with its rows.
3. **One LLM call.** Gemini (temperature 0) receives only the retrieved evidence.
   It returns structured JSON (Pydantic-validated): an answer, the evidence IDs it used,
   and an exact quote from each. Invalid JSON is retried at most once.
4. **Deterministic tools.** The LLM never does arithmetic. For a calculation it
   returns `calculate` with a formula ID and the inputs, and Python computes the result.
   The same applies to the decision tree in Figure 7.1.1 (`evaluate_figure`).
   A tool is only offered when its source is in the retrieved evidence.
5. **Citation validation.** Each cited ID must belong to the evidence that was sent, and
   each quote must occur in that chunk. Sources are built from the chunk metadata,
   never from LLM text. With no verified citation, the service abstains.

## Requirements

- Python 3.11+ (the pinned versions in `requirements.txt` were run on Python 3.13).
- The reference PDF. It is **not** part of this repository and must not be committed.
- A Gemini API key, for `/ask` only. The build, the tests and `/health` work without one.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env            # then set GEMINI_API_KEY in .env (never commit it)
```

Place the book at `data/Machine_Learning_Essentials.pdf` (git-ignored), then build:

```bash
python -m ingest.build --strict
```

This writes `artifacts/chunks.jsonl`, `artifacts/faiss.index`, `artifacts/manifest.json`,
`artifacts/extraction_report.json` and `artifacts/curation_report.json`.
The manifest records the PDF's SHA-256, the embedding model and the package versions,
and the API refuses to start if the artifacts are missing or inconsistent.

## Run the API

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- `POST /ask`: body `{"question": "..."}`, response `{"answer": str, "sources": [...]}`.
- `GET /health`: status, chunk counts, embedding model, PDF hash, and whether the LLM is configured.
- `GET /docs`: interactive OpenAPI documentation.

| Situation | Status |
| --- | --- |
| Answer, or the abstain response | 200 |
| Empty, blank, missing or over-long question; malformed JSON | 422 |
| LLM not configured, or the LLM call failed after its retry | 503 |
| Gemini usage quota exhausted | 503 with `Retry-After` and `X-LLM-Error: quota_rate` or `quota_daily` |

```bash
curl -s -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d "{\"question\": \"What is the accuracy of the classifier in Table 5.3.1?\"}"
```

## Configuration

All settings are environment variables (a `.env` file is read if present; real
environment variables win).

| Variable | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | – | Required for `/ask`. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Any Gemini model that supports JSON output. |
| `LLM_TIMEOUT_S` | 60 | Per-call timeout. |
| `LLM_MAX_RETRIES` | 1 | Retries when the output is invalid or a transient error occurs. |
| `DOCUMIND_DENSE_K` / `DOCUMIND_BM25_K` | 20 / 20 | Candidates per retriever. |
| `DOCUMIND_RRF_K` | 60 | RRF constant. |
| `DOCUMIND_FINAL_K` | 8 | Chunks sent to the LLM (before linked expansions). |
| `DOCUMIND_ARTIFACTS_DIR` | `artifacts` | Where the build output is read from. |

## Tests and evaluation

```bash
pytest -q                          # unit + API tests; extraction/artifact tests need the PDF and a build
python -m eval.run_eval --retrieval-only
python -m eval.run_eval            # full end-to-end run; needs GEMINI_API_KEY
```

The question sets are in `eval/questions/`:

- `dev.json` (5): used while developing.
- `test.json` (25, five per category: text, table, figure, calculation, out-of-book): held out.
- `benchmarks.json`: the 4 questions from the assignment, run separately.

The sets do not overlap. Results are written to `eval/results/`.

## Running on Kaggle

The development machine has no local Python, so all builds, tests and evaluations
were run on Kaggle with `notebooks/DocuMind_Kaggle_Execution.ipynb`. The notebook
reads the source and the PDF from two **private** Kaggle datasets, reads the Gemini key
from the Kaggle secret `GEMINI_API_KEY` (never printed), and runs these steps:
unit tests, strict build, all tests, an API smoke test under uvicorn, then the evaluation.

## Repository layout

```
app/            FastAPI service: config, schemas, knowledge base, retrieval, LLM adapter,
                reasoning, calculators, figure evaluator, citation validator
ingest/         PDF extraction, curated-data verification, chunk/index build, inspection tool
data/curated/   hand-transcribed tables, figures and formulas (verified against the PDF)
artifacts/      build output (faiss.index is git-ignored; rebuild it locally)
eval/           question sets, evaluation runner, results
tests/          pytest suite
notebooks/      Kaggle execution notebook
tools/          PowerShell helpers used to package and run on Kaggle
```

## Data and publication note

The book is a private source document. The PDF is git-ignored and must not be pushed.
`artifacts/chunks.jsonl` and `data/curated/` contain text derived from the book, so they
should be reviewed before any repository is shared. The repository must be **private**.
