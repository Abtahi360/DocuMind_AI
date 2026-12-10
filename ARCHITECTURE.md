# Architecture

DocuMind AI answers questions about one book, `Machine_Learning_Essentials.pdf`. It has two parts:

- an **offline build**, which turns the PDF into a checked knowledge base;
- an **online API**, which turns a question into an answer with citations.

## 1. How the PDF becomes chunks (offline: `python -m ingest.build`)

```
Machine_Learning_Essentials.pdf
   |
   |  ingest/pdf_extract.py: check_integrity()
   |     exists, %PDF header, opens, not encrypted, 48 pages, SHA-256, page labels
   v
PyMuPDF text with positions, fonts and drawings
   |
   |  ingest/pdf_extract.py: extract()
   |   - remove the running header (top 40 pt) and the page-number footer
   |   - sections from the PDF bookmarks + 14.35 pt bold headings (cross-checked)
   |   - captions "Figure N.N.N." / "Table N.N.N."  ->  float regions
   |       figures: from the last prose line above the caption down to the caption
   |       tables:  from the caption down to the next single-line prose row
   |                (plus the booktabs rules)
   |   - boxes (filled rectangles)  ->  definition / worked example / key idea / summary
   |   - equation lines "(2.2.1)"  ->  replaced by the curated equation text
   |   - paragraphs: bold lead-in terms, indents, line gaps; continued across
   |     page breaks and floats when the sentence is unfinished
   |   - dehyphenation (document vocabulary), Unicode NFKC (superscripts kept), "10 000" -> "10000"
   v
units (typed text blocks)   +   float regions   +   equations
   |
   |  ingest/curated.py: verify_all()
   |   data/curated/tables.json    15 tables: every cell located in its row and
   |                               column band on the page and compared
   |   data/curated/figures.json   18 figures: caption + text found inside the drawing
   |   data/curated/formulas.json   8 formulas: snippets found on the page
   v   (--strict: the build stops if anything does not verify)
   |
   |  ingest/build.py: build_chunks()
   v
chunks (one self-contained unit each, typed IDs)
   text:0001 ...            definitions, terms, paragraphs, worked examples,
                            key ideas, summaries, exercises, lists
   table:A.1.1              whole table: caption + header + one line per row
   table:A.1.1#row2         one row as "column = value" pairs (child of the table)
   figure:7.1.1             caption + description + facts (explicit / approximate)
   equation:2.2.1           book equation with its worked example
   formula:house_price      numeric model used by a worked example
   links: equation <-> worked example, exercise -> model (Exercise 3.1 -> formula:house_price)
   |
   |  app/embedding.py: BAAI/bge-small-en-v1.5, normalised vectors
   v
artifacts/faiss.index (IndexFlatIP)   artifacts/chunks.jsonl   artifacts/manifest.json
                                       artifacts/curation_report.json, extraction_report.json
```

**Why these chunks.** Each chunk is one unit the book itself defines, so a chunk never cuts a table, a formula or a worked example in half. Units range from about 150 to 1,200 characters, well under the 512-token limit of the embedding model.

Tables get two levels:

- the whole table, so the model sees the full comparison;
- one chunk per row, so a question about one algorithm matches its row precisely.

A row hit is always mapped back to its parent table before it reaches the LLM.

## 2. How a question becomes an answer (online: `POST /ask`)

```
{"question": "..."}
   |  FastAPI (app/main.py): Pydantic validation -> 422 for empty/blank/too long
   v
HybridRetriever (app/retrieval.py)
   - label lookup: "Table 3.5.1", "Figure 7.1.1", "Equation 2.2.1" are always included
   - dense: FAISS top 20 (query gets the BGE query instruction)
   - lexical: BM25 top 20 (rebuilt from chunks.jsonl at startup)
   - Reciprocal Rank Fusion (k = 60), table rows -> parent table, top 8
   - expansion along curated links (max 4), context capped at 16,000 characters
   v
Answerer (app/reasoning.py): ONE LLM call (Gemini, temperature 0, JSON schema)
   The prompt contains the evidence blocks, and the calculators / decision-tree
   evaluators whose chunks were retrieved.
   The model returns a decision:
     status = answer | abstain | calculate | evaluate_figure
     premise_ok, answer, evidence_ids, support quotes, calculation / figure inputs
   |
   +-- abstain ----------> fixed "not in the book" answer, sources = []
   |
   +-- calculate --------> app/calculators.py (Python, no eval): the book's formula,
   |                       working shown; missing inputs are listed;
   |                       unknown formula -> abstain
   |
   +-- evaluate_figure --> app/figure_evaluator.py: walks Figure 7.1.1's tree
   |                       ("above" = strict >); missing branch information is asked for
   |
   +-- answer -----------> app/citation_validator.py:
                           - IDs must be among the evidence actually supplied
                           - each cited block needs an exact quote (5-25 words)
                           - unverified citations are dropped; none left -> abstain
   v
sources built by the server from chunk metadata (never by the LLM), validated and de-duplicated
{"answer": "...", "sources": [{"section", "page", "type", "label"}]}
```

**Failures.**

| Situation | Response |
|---|---|
| LLM error or timeout (after at most one retry) | HTTP 503, never disguised as "not in the book" |
| Missing API key | HTTP 503 with a clear message |
| Missing or corrupt artifacts | startup fails with a message naming the build command |

## 3. Modules

| File | Responsibility |
|---|---|
| `app/config.py` | settings from environment / `.env` |
| `app/schemas.py` | API contract and LLM decision schema (Pydantic) |
| `app/knowledge.py` | load and cross-check manifest, chunks and FAISS index |
| `app/embedding.py` | sentence-transformers wrapper |
| `app/retrieval.py` | hybrid retrieval, RRF, expansion |
| `app/llm.py` | Gemini adapter, retry policy, test double |
| `app/reasoning.py` | prompt, single LLM decision, tool dispatch, abstention |
| `app/calculators.py` | deterministic formula evaluators |
| `app/figure_evaluator.py` | deterministic decision-tree evaluation |
| `app/citation_validator.py` | citation authenticity and support checks |
| `app/main.py` | FastAPI app (`/ask`, `/health`, `/docs`) |
| `ingest/pdf_extract.py` | layout-aware extraction |
| `ingest/curated.py` | verification of curated tables, figures, formulas |
| `ingest/build.py` | chunks, embeddings, FAISS, manifest |
| `ingest/inspect_pdf.py` | PNG crops of every float + unit dump for manual review |
| `eval/run_eval.py` | retrieval metrics and end-to-end evaluation through the API |
