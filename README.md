<!-- ═══════════════════════════════  HEADER  ═══════════════════════════════ -->
<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:7C3AED,50:4F46E5,100:2563EB&height=220&section=header&text=DocuMind%20AI&fontSize=64&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=A%20PDF%20chatbot%20that%20actually%20understands%20the%20book&descSize=18&descAlignY=58" width="100%" alt="DocuMind AI banner"/>

<a href="#-how-it-works">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1200&color=7C3AED&center=true&vCenter=true&width=720&lines=Ask+the+book.+Get+a+cited+answer.;Reads+tables+%F0%9F%93%8A+%C2%B7+Sees+figures+%F0%9F%8C%B3+%C2%B7+Does+the+maths+%F0%9F%A7%AE;Never+makes+things+up+%E2%80%94+it+abstains+instead.;Hybrid+RAG+%C2%B7+FastAPI+%C2%B7+FAISS+%C2%B7+Gemini" alt="Typing SVG"/>
</a>

<br/>

<!-- Tech badges -->
<img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
<img src="https://img.shields.io/badge/FastAPI-0.141-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
<img src="https://img.shields.io/badge/FAISS-Vector%20Search-0467DF?style=for-the-badge&logo=meta&logoColor=white" alt="FAISS"/>
<img src="https://img.shields.io/badge/Google%20Gemini-LLM-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini"/>
<br/>
<img src="https://img.shields.io/badge/BGE--small--en--v1.5-Embeddings-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"/>
<img src="https://img.shields.io/badge/PyMuPDF-PDF%20Parsing-E34F26?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="PyMuPDF"/>
<img src="https://img.shields.io/badge/Pydantic-v2-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic"/>
<img src="https://img.shields.io/badge/Kaggle-Verified%20Runs-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle"/>

<!-- Quality badges -->
<br/>
<img src="https://img.shields.io/badge/tests-80%20passed-success?style=flat-square&logo=pytest&logoColor=white" alt="Tests"/>
<img src="https://img.shields.io/badge/tables-15%2F15%20verified-success?style=flat-square" alt="Tables"/>
<img src="https://img.shields.io/badge/figures-18%2F18%20verified-success?style=flat-square" alt="Figures"/>
<img src="https://img.shields.io/badge/formulas-8%2F8%20verified-success?style=flat-square" alt="Formulas"/>
<img src="https://img.shields.io/badge/Recall%405-1.00-blueviolet?style=flat-square" alt="Recall@5"/>
<img src="https://img.shields.io/badge/MRR-0.95-blueviolet?style=flat-square" alt="MRR"/>

<!-- GitHub badges: replace your-username/DocuMind_AI with the real repository path -->
<br/>
<a href="https://github.com/your-username/DocuMind_AI/stargazers"><img src="https://img.shields.io/github/stars/your-username/DocuMind_AI?style=social" alt="GitHub stars"/></a>
<a href="https://github.com/your-username/DocuMind_AI/network/members"><img src="https://img.shields.io/github/forks/your-username/DocuMind_AI?style=social" alt="GitHub forks"/></a>
<a href="https://github.com/your-username/DocuMind_AI/watchers"><img src="https://img.shields.io/github/watchers/your-username/DocuMind_AI?style=social" alt="GitHub watchers"/></a>
<img src="https://img.shields.io/github/last-commit/your-username/DocuMind_AI?style=flat-square&color=7C3AED" alt="Last commit"/>
<img src="https://img.shields.io/github/repo-size/your-username/DocuMind_AI?style=flat-square&color=4F46E5" alt="Repo size"/>

<br/><br/>

<a href="#-demo"><img src="https://img.shields.io/badge/🎬_Watch_the_Demo-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Demo"/></a>
<a href="#-quick-start"><img src="https://img.shields.io/badge/⚡_Quick_Start-7C3AED?style=for-the-badge" alt="Quick start"/></a>
<a href="ARCHITECTURE.md"><img src="https://img.shields.io/badge/🏗️_Architecture-2563EB?style=for-the-badge" alt="Architecture"/></a>
<a href="TEST_REPORT.md"><img src="https://img.shields.io/badge/🧪_Test_Report-16A34A?style=for-the-badge" alt="Test report"/></a>

</div>

<br/>

> [!IMPORTANT]
> ### 💡 *"We expected an intelligent solution, not just an implementation of AI tools."*
> **DocuMind AI** is the answer to that challenge. It is a FastAPI service that answers questions about one book, *Machine Learning Essentials* (48 pages), and **only** that book. Each answer cites its **section, page, type and label**. Tables keep their rows and columns, figures are searchable, every calculation is done in Python, and when the book has no answer, the service says so.

---

## 📑 Table of Contents

<details open>
<summary><b>Click to expand / collapse</b></summary>

- [🏆 The Challenge, Solved](#-the-challenge-solved)
- [✨ Features](#-features)
- [🧠 How It Works](#-how-it-works)
- [🎯 Key Design Choices](#-key-design-choices)
- [📊 Verified Results](#-verified-results)
- [⚡ Quick Start](#-quick-start)
- [🔌 API Reference](#-api-reference)
- [⚙️ Configuration](#️-configuration)
- [🧪 Testing & Evaluation](#-testing--evaluation)
- [☁️ Running on Kaggle](#️-running-on-kaggle)
- [📁 Project Structure](#-project-structure)
- [🛠️ Tech Stack](#️-tech-stack)
- [🚧 Limitations & Roadmap](#-limitations--roadmap)
- [🎬 Demo](#-demo)
- [📚 Documentation](#-documentation)
- [⭐ Support](#-support)

</details>

---

## 🏆 The Challenge, Solved

Mr. X's one-day chatbot failed four questions. DocuMind AI answers all four from the book, with a citation each time.

| # | 😵 Problem | ❓ Question | 🤦 Mr. X's chatbot | ✅ DocuMind AI | 🔧 How |
|:-:|---|---|---|---|---|
| 1 | 📊 **Can't read tables** | *"Which algorithms are slow to scale to big data?"* | "Sorry, that's not in the book." | **k-NN and kernel SVM** · 📍 Table A.1.1, p. 47 | Table rows kept as `column = value` chunks |
| 2 | 🌳 **Can't see figures** | *"Loan tree: income above 40k, debt ratio 0.5. Approve?"* | "What tree?" | **No, reject** · 📍 Figure 7.1.1, p. 33 | Deterministic decision-tree evaluator |
| 3 | 🧮 **Can't do maths** | *"House-price model: 70 m², 5 years old. Price?"* | "Somewhere between cheap and expensive." | **$179,500** = 40 + 2.1 × 70 − 1.5 × 5 · 📍 p. 16 | Book formula, evaluated in Python |
| 4 | 🤥 **Makes things up** | *"Does ridge regression set weights to exactly zero?"* | "Yes! Everyone knows that." | **No, only lasso does** · 📍 Table 3.5.1, p. 18 | False-premise check + validated citations |

<div align="center">

**🎉 4 / 4 challenges handled. ✅**

</div>

---

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 📖 Faithful PDF understanding
- 🧩 Layout-aware extraction with **PyMuPDF**
- 📊 **15 tables** keep their row and column structure
- 🌳 **18 figures** become searchable text
- ➗ **8 formulas** linked to their worked examples
- 🧹 Running headers removed, broken words rejoined, superscripts kept (m², R²)

</td>
<td width="50%" valign="top">

### 🔎 Smart hybrid retrieval
- 🧬 Dense search: **BGE-small** + **FAISS**
- 🔤 Lexical search: **BM25**
- 🔀 Combined with **Reciprocal Rank Fusion**
- 🏷️ A question that names "Table 7.3.1" or "Figure 7.1.1" always gets that item
- 🔗 Linked chunks added: a formula with its worked example, a table with its rows

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🛡️ Answers you can check
- 🎯 **One** LLM call at temperature 0, with structured JSON output
- 📌 Each citation needs an **exact quote** from its chunk
- 🏗️ Sources are built from chunk metadata, **never** from LLM text
- 🙅 Fixed abstain response when the book has no answer
- ⚠️ False premises are corrected from the book

</td>
<td width="50%" valign="top">

### 🧮 Deterministic tools
- 🐍 **All arithmetic in Python**, never in the LLM
- 📝 The working is shown for every calculation
- 🌳 Figure 7.1.1's decision tree is walked in code
- ❔ Missing inputs are asked for, not guessed
- 🔒 A tool is offered only when its source was retrieved

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🚀 Production-minded API
- ⚡ **FastAPI** with Pydantic validation
- 🩺 `/health` reports chunk counts, model and PDF hash
- 📘 Interactive docs at `/docs`
- 🚦 Clear 422 / 503 errors, with `Retry-After` on quota limits

</td>
<td width="50%" valign="top">

### ✅ Verified build
- 🔐 SHA-256 integrity check of the PDF
- 🧪 `--strict` build: **every** table cell, figure text and formula is checked against the PDF
- 📋 The manifest records the models and package versions
- 🛑 The API refuses to start if the artifacts are missing or inconsistent

</td>
</tr>
</table>

---

## 🧠 How It Works

DocuMind AI has two parts: an **offline build** that turns the PDF into a verified knowledge base, and an **online API** that turns a question into a cited answer.

### 🏭 1. Offline build: PDF → verified knowledge base

```mermaid
flowchart LR
    A["📄 Machine_Learning_Essentials.pdf<br/>48 pages"] --> B["🔐 Integrity check<br/>header · pages · SHA-256"]
    B --> C["🧩 Layout-aware extraction<br/>PyMuPDF: text, fonts, drawings"]
    C --> D["✍️ Curated data<br/>15 tables · 18 figures · 8 formulas"]
    D --> E{"✅ Strict verification<br/>against the PDF"}
    E -->|pass| F["📦 381 typed chunks"]
    E -->|fail| X["⛔ Build stops"]
    F --> G["🧬 BGE-small-en-v1.5<br/>embeddings"]
    G --> H[("🗂️ FAISS IndexFlatIP<br/>+ manifest")]
```

### 💬 2. Online API: question → cited answer

```mermaid
flowchart TD
    Q["💬 POST /ask"] --> V{"🛂 Pydantic validation"}
    V -->|empty / blank / too long| E422["🚫 422"]
    V -->|valid| R["🔎 Hybrid retrieval<br/>label lookup + FAISS top 20 + BM25 top 20<br/>RRF k = 60 → top 8 + linked chunks"]
    R --> L["🤖 One Gemini call<br/>temperature 0 · JSON schema"]
    L -->|answer| CV["🛡️ Citation validator<br/>IDs in evidence · exact quotes"]
    L -->|calculate| CALC["🧮 Python calculators"]
    L -->|evaluate_figure| FIG["🌳 Decision-tree evaluator"]
    L -->|abstain| AB["🙅 Not in the book<br/>sources = []"]
    CV -->|verified| OUT["📤 answer + sources<br/>built from chunk metadata"]
    CV -->|nothing verified| AB
    CALC --> OUT
    FIG --> OUT
```

> [!TIP]
> For the full design, with ASCII diagrams and the reasons behind each choice, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## 🎯 Key Design Choices

<details open>
<summary><b>📊 Tables: two levels of chunks</b></summary>
<br/>

A table flattened into one line of text loses its meaning. Each table is therefore stored twice:

- **The whole table** (`table:A.1.1`): caption, header and one line per row, so the LLM sees the full comparison.
- **One chunk per row** (`table:A.1.1#row2`): written as `column = value` pairs, so a question about one algorithm matches its row exactly.

A matching row is always mapped back to its parent table before it reaches the LLM. All 15 tables were transcribed by hand into `data/curated/tables.json`, and the build checks **every cell** against its row and column on the PDF page.

</details>

<details open>
<summary><b>🌳 Figures: searchable without a vision model</b></summary>
<br/>

The figures are drawn into the page as vectors, not saved as images, and some facts appear only inside a figure. Each of the 18 figures has a curated entry in `data/curated/figures.json` with:

- its **caption**, **section** and **page**;
- a **description** of what the figure shows;
- **facts**, each marked *explicit* (printed in the figure) or *approximate* (read from the plot).

The build checks the caption and the required figure text against the text found inside the drawing on the PDF page. The descriptions are committed, so the tool runs **without a vision model**. `python -m ingest.inspect_pdf` renders a PNG crop of every table and figure for manual review.

</details>

<details open>
<summary><b>🧮 Maths: the LLM chooses, Python calculates</b></summary>
<br/>

The LLM **never does arithmetic**. For a calculation it returns `calculate` with a formula ID and the inputs, and `app/calculators.py` computes the result and shows the working. Every formula is tested against the book's own worked numbers.

```text
House price = 40 + 2.1 × area − 1.5 × age          (thousands of dollars, PDF p. 16)
            = 40 + 2.1 × 70 − 1.5 × 5
            = 40 + 147 − 7.5
            = 179.5   →   $179,500
```

The decision tree in Figure 7.1.1 works the same way (`evaluate_figure`): "above" means strictly greater than, and inputs such as "40000" or "45%" are rescaled to the figure's units.

</details>

<details>
<summary><b>✂️ Chunking: one unit the book defines = one chunk</b></summary>
<br/>

The chunks follow the book's own structure: definitions, paragraphs, worked examples, key ideas, summaries, exercises, tables, figures and formulas. A chunk therefore **never cuts a table, a formula or a worked example in half**. Chunks range from about 150 to 1,200 characters, well under the 512-token limit of the embedding model.

| Chunk type | Count |
|---|:-:|
| 📝 Term paragraphs | 140 |
| 📊 Table rows | 71 |
| 📘 Definitions | 49 |
| ✏️ Exercises | 35 |
| 📄 Paragraphs | 18 |
| 🌳 Figures | 18 |
| 📊 Tables | 15 |
| 🧪 Worked examples | 10 |
| 📋 Summaries | 9 |
| ➗ Formulas | 8 |
| 💡 Key ideas · 📃 Lists · 📕 Front matter | 5 · 2 · 1 |
| **Total** | **381** |

</details>

<details>
<summary><b>🛡️ Honesty: citations are checked, and the service abstains when it should</b></summary>
<br/>

- Each cited ID must belong to the evidence that was actually sent to the LLM.
- Each cited chunk needs an **exact quote** of 5 to 25 words that occurs in it.
- Unverified citations are dropped. If none are left, the service **abstains**.
- An LLM error is returned as HTTP 503. It is **never** disguised as "not in the book".

The abstain response is always exactly:

```json
{"answer": "The reference book does not contain enough information to answer this question.", "sources": []}
```

</details>

---

## 📊 Verified Results

<div align="center">

| 🏗️ Strict build | 🧪 Test suite | 🔎 Retrieval (held-out test set) |
|:-:|:-:|:-:|
| **15/15** tables · **18/18** figures · **8/8** formulas | **80 / 80** passed | **Recall@5 = 1.00** · **MRR = 0.95** |

</div>

| Question set | Questions scored | Recall@5 | MRR |
|---|:-:|:-:|:-:|
| 🏆 Benchmarks (the 4 assignment questions) | 4 | **1.00** | **1.00** |
| 🛠️ Dev | 4 | **1.00** | **1.00** |
| 🔒 Held-out test | 20 | **1.00** | **0.95** |

> [!NOTE]
> Every number above comes from real runs of the Kaggle execution notebook. Out-of-book questions have no expected evidence, so they are not counted in the retrieval scores. See **[TEST_REPORT.md](TEST_REPORT.md)** for the per-question results and the failures that were found and fixed.

---

## ⚡ Quick Start

### 📋 Prerequisites

- 🐍 **Python 3.11+** (the pinned versions were run on Python 3.13)
- 📄 The reference PDF, `Machine_Learning_Essentials.pdf` (**not** included in this repository)
- 🔑 A **Gemini API key**, needed for `/ask` only. The build, the tests and `/health` work without one.

### 🛠️ Installation

```bash
# 1️⃣ Clone the repository
git clone https://github.com/your-username/DocuMind_AI.git
cd DocuMind_AI

# 2️⃣ Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # 🪟 Windows: .venv\Scripts\activate

# 3️⃣ Install the dependencies
pip install -r requirements.txt

# 4️⃣ Configure the environment
cp .env.example .env               # 🪟 Windows: copy .env.example .env
# then set GEMINI_API_KEY in .env (never commit it)
```

### 🏗️ Build the knowledge base

Place the book at `data/Machine_Learning_Essentials.pdf` (it is git-ignored), then run:

```bash
python -m ingest.build --strict
```

This writes `chunks.jsonl`, `faiss.index`, `manifest.json`, `extraction_report.json` and `curation_report.json` to `artifacts/`.

### 🚀 Run the API

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000/docs** for the interactive API docs. 🎉

---

## 🔌 API Reference

| Method | Endpoint | Description |
|:-:|---|---|
| 🟢 `POST` | `/ask` | Ask a question. Returns an answer with its sources. |
| 🔵 `GET` | `/health` | Status, chunk counts, embedding model, PDF hash, and whether the LLM is configured |
| 🔵 `GET` | `/docs` | Interactive OpenAPI documentation |

### 📨 Example

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Which algorithms are slow to scale to big data?"}'
```

```json
{
  "answer": "The algorithms that are slow to scale to big data are k-nearest neighbours and Kernel SVM.",
  "sources": [
    {"section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table", "label": "Table A.1.1"}
  ]
}
```

> `page` is the PDF page (1 to 48). `type` is `text`, `table`, `figure` or `formula`. `label` is the table or figure number, or empty.

### 🚦 Status codes

| Code | When |
|:-:|---|
| ✅ `200` | An answer, or the abstain response |
| 🚫 `422` | Empty, blank, missing or over-long question; malformed JSON |
| ⏳ `503` | LLM not configured, or the LLM call failed after its retry |
| ⏳ `503` + `Retry-After` | Gemini quota exhausted (`X-LLM-Error: quota_rate` or `quota_daily`) |

---

## ⚙️ Configuration

All settings are environment variables. A `.env` file is read if it exists, and real environment variables take precedence.

<details>
<summary><b>🔧 Show all variables</b></summary>
<br/>

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | – | 🔑 Required for `/ask` |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Any Gemini model that supports JSON output |
| `LLM_PROVIDER` | `gemini` | LLM backend |
| `LLM_TIMEOUT_S` | `60` | Timeout per call, in seconds |
| `LLM_MAX_RETRIES` | `1` | Retries on invalid output or a transient error |
| `DOCUMIND_DENSE_K` / `DOCUMIND_BM25_K` | `20` / `20` | Candidates per retriever |
| `DOCUMIND_RRF_K` | `60` | RRF constant |
| `DOCUMIND_FINAL_K` | `8` | Chunks sent to the LLM, before linked chunks are added |
| `DOCUMIND_MAX_EXPANSIONS` | `4` | Most linked chunks that can be added |
| `DOCUMIND_MAX_CONTEXT_CHARS` | `16000` | Context size cap |
| `DOCUMIND_ARTIFACTS_DIR` | `artifacts` | Build output folder |
| `DOCUMIND_CURATED_DIR` | `data/curated` | Curated tables, figures and formulas |

</details>

---

## 🧪 Testing & Evaluation

```bash
pytest -q                                   # 🧪 unit + API tests (80)
python -m eval.run_eval --retrieval-only    # 🔎 retrieval metrics
python -m eval.run_eval                     # 🤖 full end-to-end run (needs GEMINI_API_KEY)
```

<details>
<summary><b>🗂️ Test suite breakdown (80 tests)</b></summary>
<br/>

| File | Tests | What it covers |
|---|:-:|---|
| `test_api.py` | 18 | 200/422/503 contract, exact abstain body, `/health`, `/docs`, LLM failures, quota handling, startup checks |
| `test_extraction.py` | 15 | PDF integrity, sections, floats, de-hyphenation, superscripts, equations, lists |
| `test_calculators.py` | 13 | Every formula against the book's worked numbers, plus invalid inputs |
| `test_figure_evaluator.py` | 10 | All four leaves of the Figure 7.1.1 tree, values at and around each threshold, rescaling |
| `test_reasoning.py` | 9 | Answer, abstain, false premise, calculate, needs-input, unsupported tool |
| `test_artifacts.py` | 8 | Manifest consistency, typed IDs, links, benchmark retrieval in the top 5 |
| `test_citation_validator.py` | 7 | Unknown IDs, quotes not in the chunk, deduplication, unsupported numbers |

</details>

<details>
<summary><b>📝 Question sets</b></summary>
<br/>

| Set | Size | Purpose |
|---|:-:|---|
| `eval/questions/benchmarks.json` | 4 | 🏆 Mr. X's four questions from the assignment |
| `eval/questions/dev.json` | 5 | 🛠️ Used during development |
| `eval/questions/test.json` | 25 | 🔒 Held out: 5 each for text, table, figure, calculation and out-of-book |

The sets do not overlap. Results are written to `eval/results/`.

</details>

---

## ☁️ Running on Kaggle

The builds, tests and evaluations were run with **[`notebooks/DocuMind_Kaggle_Execution.ipynb`](notebooks/DocuMind_Kaggle_Execution.ipynb)**. The notebook:

1. 📥 reads the source code and the PDF from two **private** Kaggle datasets;
2. 🔑 reads the Gemini key from the Kaggle secret `GEMINI_API_KEY` (never printed);
3. ▶️ runs the unit tests, the strict build, all tests, an API smoke test under uvicorn, and the evaluation;
4. 📦 saves the artifacts and logs as notebook output.

---

## 📁 Project Structure

```text
DocuMind_AI/
├── 🚀 app/                    FastAPI service
│   ├── main.py                  /ask, /health, /docs
│   ├── config.py                settings from the environment
│   ├── schemas.py               API contract + LLM decision schema
│   ├── knowledge.py             loads and checks the artifacts
│   ├── embedding.py             sentence-transformers wrapper
│   ├── retrieval.py             hybrid retrieval, RRF, linked chunks
│   ├── llm.py                   Gemini adapter, retry policy
│   ├── reasoning.py             prompt, decision, tool dispatch
│   ├── calculators.py           🧮 deterministic formulas
│   ├── figure_evaluator.py      🌳 decision-tree evaluation
│   └── citation_validator.py    🛡️ citation checks
├── 🏭 ingest/                 offline build
│   ├── pdf_extract.py           layout-aware extraction
│   ├── curated.py               verification against the PDF
│   ├── build.py                 chunks, embeddings, FAISS, manifest
│   └── inspect_pdf.py           PNG crops for manual review
├── ✍️ data/curated/           tables, figures, formulas (verified)
├── 📦 artifacts/              build output
├── 📊 eval/                   question sets, runner, results
├── 🧪 tests/                  pytest suite
├── 📓 notebooks/              Kaggle execution notebook
├── 🛠️ tools/                  PowerShell helpers for Kaggle
├── 📄 ARCHITECTURE.md
├── 📄 TEST_REPORT.md
├── 📄 AI_USAGE.md
├── 🔒 .env.example
└── 📋 requirements.txt
```

---

## 🛠️ Tech Stack

<div align="center">

| Layer | Technology |
|:-:|:-:|
| 🌐 **API** | <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white"/> <img src="https://img.shields.io/badge/Uvicorn-499848?style=flat-square&logo=gunicorn&logoColor=white"/> <img src="https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white"/> |
| 📄 **PDF parsing** | <img src="https://img.shields.io/badge/PyMuPDF-E34F26?style=flat-square&logo=adobeacrobatreader&logoColor=white"/> |
| 🧬 **Embeddings** | <img src="https://img.shields.io/badge/BAAI%2Fbge--small--en--v1.5-FFD21E?style=flat-square&logo=huggingface&logoColor=black"/> <img src="https://img.shields.io/badge/sentence--transformers-FF6F00?style=flat-square"/> |
| 🔎 **Retrieval** | <img src="https://img.shields.io/badge/FAISS-0467DF?style=flat-square&logo=meta&logoColor=white"/> <img src="https://img.shields.io/badge/BM25-rank--bm25-6366F1?style=flat-square"/> <img src="https://img.shields.io/badge/RRF-fusion-8B5CF6?style=flat-square"/> |
| 🤖 **LLM** | <img src="https://img.shields.io/badge/Google%20Gemini-8E75B2?style=flat-square&logo=googlegemini&logoColor=white"/> |
| 🧪 **Testing** | <img src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white"/> <img src="https://img.shields.io/badge/HTTPX-1E293B?style=flat-square"/> |
| ☁️ **Execution** | <img src="https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white"/> <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white"/> |

</div>

---

## 🚧 Limitations & Roadmap

**Known limitations**

- 🌳 Figures are answered from curated descriptions that were checked against the figure text. Values read from the plot itself (for example, the early-stopping epoch in Figure 5.5.1) cannot be verified from text alone.
- 📏 Retrieval was measured on 28 questions, so the confidence intervals are wide.
- 📚 The service is built for one book. A new PDF needs its own curated tables, figures and formulas.

**Ideas for later**

- [ ] 🐳 Docker setup
- [ ] 💬 Chat history and follow-up questions
- [ ] 🌊 Streaming answers
- [ ] 🖥️ A simple web page that shows the matching table or figure next to the answer
- [ ] 💰 Cost and latency tracking per request

---

## 🎬 Demo

<div align="center">

<a href="#"><img src="https://img.shields.io/badge/▶️_Watch_the_Demo_Video-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Demo video"/></a>

*The demo runs the tool, explains the main choices, and answers one table, one figure and one calculation question.*

</div>

---

## 📚 Documentation

| 📄 Document | 📝 What is inside |
|---|---|
| 🏗️ **[ARCHITECTURE.md](ARCHITECTURE.md)** | How the PDF becomes chunks, and how a question becomes an answer |
| 🧪 **[TEST_REPORT.md](TEST_REPORT.md)** | Test questions by type, results, and the failures found and fixed |
| 🤖 **[AI_USAGE.md](AI_USAGE.md)** | Which AI tools were used, for what, and what was changed by hand |

> [!CAUTION]
> 📄 The reference PDF is a private source document. It is git-ignored and is **not** part of this repository. Your Gemini key belongs in `.env`, which is git-ignored too. Never commit it.

---

## ⭐ Support

<div align="center">

If you found this project useful or interesting, please give it a ⭐. It helps a lot!

<a href="https://github.com/your-username/DocuMind_AI/stargazers">
  <img src="https://img.shields.io/badge/⭐_Star_this_repo-FFD700?style=for-the-badge&logo=github&logoColor=black" alt="Star this repo"/>
</a>

<br/><br/>

<a href="https://star-history.com/#your-username/DocuMind_AI&Date">
  <img src="https://api.star-history.com/svg?repos=your-username/DocuMind_AI&type=Date" alt="Star History Chart" width="600"/>
</a>

<br/><br/>

Built for the **NidusLab AI Software Engineer Intern** assessment · Made with ❤️, 🐍 and ☕

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2563EB,50:4F46E5,100:7C3AED&height=120&section=footer" width="100%" alt="footer"/>

</div>
