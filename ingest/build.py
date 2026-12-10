"""Build the knowledge base: PDF -> verified units -> chunks.jsonl + faiss.index + manifest.json.

    python -m ingest.build --pdf data/Machine_Learning_Essentials.pdf --out artifacts --strict
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
from collections import Counter
from pathlib import Path

from app.config import DEFAULT_EMBEDDING_MODEL, PROJECT_ROOT
from app.textnorm import normalize_text

from .curated import load_curated, verify_all
from .pdf_extract import extract

KIND_PREFIX = {
    "definition": "Definition",
    "worked_example": "Worked example",
    "key_idea": "Key idea",
    "summary": "Chapter summary",
    "term": "Term",
    "exercise": "Exercise (a question printed in the book, not an answer)",
    "list": "Checklist",
    "paragraph": "",
    "front_matter": "Title page",
}


def _row_sentence(table: dict, row: list[str]) -> str:
    headers = table["headers"]
    first_header = headers[0] or "Item"
    if table.get("orientation") == "matrix":
        parts = [f"{table['column_header']} {headers[c]} = {row[c]}" for c in range(1, len(row))]
        return f"{table['row_header']} {row[0]}: " + "; ".join(parts)
    parts = [f"{headers[c]} = {row[c]}" for c in range(1, len(row))]
    return f"{first_header} '{row[0]}': " + "; ".join(parts)


def table_text(table: dict) -> str:
    lines = [f"{table['label']} (section {table['section']}, PDF page {table['page']}): {table['caption']}"]
    header = " | ".join(h or "" for h in table["headers"])
    lines.append(f"Columns: {header}")
    if table.get("orientation") == "matrix":
        lines.append(f"Rows are the {table['row_header'].lower()} class, columns the {table['column_header'].lower()} class.")
    for row in table["rows"]:
        lines.append("- " + _row_sentence(table, row))
    if table.get("notes"):
        lines.append(f"Note: {table['notes']}")
    return "\n".join(lines)


def figure_text(figure: dict) -> str:
    lines = [f"{figure['label']} ({figure['visual_type']}, section {figure['section']}, PDF page {figure['page']}): {figure['caption']}"]
    lines.append(f"Description: {figure['description']}")
    for fact in figure.get("facts", []):
        lines.append(f"- {fact['text']}" + ("" if fact["explicit"] else " (approximate, read from the drawing)"))
    return "\n".join(lines)


def build_chunks(extraction, tables, figures, formulas) -> list[dict]:
    chunks: list[dict] = []

    def add(chunk_id, text, source, search_prefix="", parent_id=None, kind="", title="", extra=None):
        chunk = {
            "id": chunk_id,
            "kind": kind,
            "title": title,
            "source": source,
            "parent_id": parent_id,
            "links": [],
            "text": text,
            "search_text": (search_prefix + " " + text).strip(),
        }
        if extra:
            chunk.update(extra)
        chunks.append(chunk)
        return chunk

    for n, unit in enumerate(extraction.units, start=1):
        prefix = KIND_PREFIX.get(unit["kind"], "")
        header = " ".join(p for p in [prefix, unit["label"], unit["title"]] if p)
        text = unit["text"]
        if unit["kind"] == "exercise":
            text = f"{unit['label']} (exercise question): {text}"
        add(
            f"text:{n:04d}",
            text,
            {"section": unit["section"], "page": unit["page"], "type": "text", "label": ""},
            search_prefix=f"{unit['section']}. {header}.",
            kind=unit["kind"],
            title=unit["title"] or unit["label"],
            extra={"pages": unit["pages"], "label_in_book": unit["label"]},
        )
    for table in tables:
        source = {"section": table["section"], "page": table["page"], "type": "table", "label": table["label"]}
        add(table["id"], table_text(table), source, search_prefix=table["section"], kind="table", title=table["caption"])
        for r, row in enumerate(table["rows"]):
            add(
                f"{table['id']}#row{r + 1}",
                f"{table['label']} ({table['caption']}) row: " + _row_sentence(table, row),
                source,
                parent_id=table["id"],
                kind="table_row",
                title=row[0],
            )
    for figure in figures:
        source = {"section": figure["section"], "page": figure["page"], "type": "figure", "label": figure["label"]}
        add(figure["id"], figure_text(figure), source, search_prefix=figure["section"], kind="figure", title=figure["caption"])
    for formula in formulas:
        source = {"section": formula["section"], "page": formula["page"], "type": "formula", "label": ""}
        text = formula["chunk_text"]
        if not formula["book_explicit"]:
            text += f" (Derived from the book: {formula['derivation']})"
        add(formula["id"], text, source, search_prefix=f"{formula['section']}. {formula['title']}. formula calculation", kind="formula", title=formula["title"])

    # ---- links ---------------------------------------------------------------
    by_id = {c["id"]: c for c in chunks}
    worked = {normalize_text(c["title"]).lower(): c["id"] for c in chunks if c["kind"] == "worked_example"}
    exercises = {c.get("label_in_book", ""): c["id"] for c in chunks if c["kind"] == "exercise"}
    unresolved = []
    for formula in formulas:
        for link in formula.get("links", []):
            (kind, value), = link.items()
            target = None
            if kind == "worked_example":
                target = worked.get(value.lower())
            elif kind == "exercise":
                target = exercises.get(f"Exercise {value}")
            else:
                target = f"{kind}:{value}" if f"{kind}:{value}" in by_id else None
            if target is None:
                unresolved.append(f"{formula['id']} -> {kind} {value}")
                continue
            for a, b in ((formula["id"], target), (target, formula["id"])):
                if b not in by_id[a]["links"]:
                    by_id[a]["links"].append(b)
    for n, chunk in enumerate(chunks):
        chunk["vector_row"] = n
    if unresolved:
        print("WARNING unresolved links:", unresolved, file=sys.stderr)
    return chunks, unresolved


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("pymupdf", "faiss", "sentence_transformers", "numpy", "rank_bm25", "torch", "transformers"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", None) or getattr(module, "VersionBind", None)
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", default=str(PROJECT_ROOT / "data" / "Machine_Learning_Essentials.pdf"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "artifacts"))
    parser.add_argument("--curated", default=str(PROJECT_ROOT / "data" / "curated"))
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--strict", action="store_true", help="fail if any curated item does not verify")
    args = parser.parse_args(argv)

    pdf = Path(args.pdf)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables, figures, formulas = load_curated(Path(args.curated))
    equation_texts = {f["id"]: f["display"] for f in formulas if f["id"].startswith("equation:")}

    extraction = extract(pdf, equation_texts)
    if not extraction.integrity.get("ok"):
        print("PDF integrity check failed:", extraction.integrity["errors"], file=sys.stderr)
        return 2
    curation = verify_all(pdf, extraction, tables, figures, formulas)
    (out / "curation_report.json").write_text(json.dumps(curation, indent=2, ensure_ascii=False), encoding="utf-8")
    print("curation summary:", curation["summary"], "all_verified:", curation["all_verified"])
    for kind in ("tables", "figures", "formulas"):
        for item in curation[kind]:
            if item["status"] != "verified":
                print(f"  NOT VERIFIED {item['id']}: {item['errors']}")

    chunks, unresolved = build_chunks(extraction, tables, figures, formulas)
    kinds = Counter(c["kind"] for c in chunks)
    (out / "extraction_report.json").write_text(
        json.dumps(
            {
                "integrity": extraction.integrity,
                "warnings": extraction.warnings,
                "sections": extraction.sections,
                "pages": extraction.pages,
                "equations": extraction.equations,
                "floats": {k: {kk: vv for kk, vv in v.items() if kk != "region_text"} for k, v in extraction.floats.items()},
                "unit_kinds": Counter(u["kind"] for u in extraction.units),
                "unresolved_links": unresolved,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if args.strict and (not curation["all_verified"] or unresolved):
        print("Strict mode: curation or links failed; artifacts not written.", file=sys.stderr)
        return 3

    import faiss

    from app.embedding import Embedder, resolve_revision

    revision = resolve_revision(args.model)
    embedder = Embedder(args.model, revision=revision)
    vectors = embedder.encode_documents([c["search_text"] for c in chunks])
    index = faiss.IndexFlatIP(embedder.dim)
    index.add(vectors)
    faiss.write_index(index, str(out / "faiss.index"))
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "pdf": {"name": pdf.name, "sha256": extraction.integrity["sha256"], "pages": extraction.integrity["page_count"]},
        "embedding": {"model": args.model, "revision": revision, "dim": embedder.dim, "normalized": True, "query_instruction": True},
        "index": {"type": "IndexFlatIP", "metric": "inner_product (cosine on normalised vectors)", "ntotal": index.ntotal},
        "counts": {"chunks": len(chunks), **{f"kind_{k}": v for k, v in sorted(kinds.items())}},
        "curation": curation["summary"] | {"all_verified": curation["all_verified"]},
        "sections": extraction.sections,
        "versions": _versions(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(chunks)} chunks, index ntotal={index.ntotal}, dim={embedder.dim} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
