"""Verification of the curated tables, figures and formulas against the PDF itself.

Tables: every cell is located on the page. For each row, the first word of every
cell must sit on the same baseline (+-3 pt) with columns in left-to-right order,
and rows must appear top to bottom. Then the words inside each cell's column band
and row band are concatenated and must equal the curated cell (compared on
letters and digits only, so line-break hyphens and punctuation do not matter).
This checks the row/column relationships, not just word presence.

Figures: the caption must match, and every ``vector_text_required`` string must
occur in the text found inside the figure region.

Formulas: every ``verify_snippets`` string must occur on the stated page.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.textnorm import compact, fold

from .pdf_extract import Extraction, float_words


def letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", fold(text))


def load_curated(curated_dir: Path) -> tuple[list, list, list]:
    curated_dir = Path(curated_dir)
    tables = json.loads((curated_dir / "tables.json").read_text(encoding="utf-8"))["tables"]
    figures = json.loads((curated_dir / "figures.json").read_text(encoding="utf-8"))["figures"]
    formulas = json.loads((curated_dir / "formulas.json").read_text(encoding="utf-8"))["formulas"]
    return tables, figures, formulas


# ----------------------------------------------------------------------- tables


def _row_position(grid_row: list[str], words: list[tuple], min_y: float) -> tuple[float, list[float]] | None:
    """Find the baseline where the first words of all cells of this row line up left to right."""
    cells = [(c, letters(cell)) for c, cell in enumerate(grid_row) if letters(cell)]
    if not cells:
        return None
    first_col, first_key = cells[0]
    candidates = sorted(
        {round(w[1], 1) for w in words if w[1] > min_y and letters(w[4]) and first_key.startswith(letters(w[4]))}
    )
    for y in candidates:
        xs: list[float] = []
        last_x = -1.0
        ok = True
        for _, key in cells:
            options = sorted(
                w[0] for w in words if abs(w[1] - y) <= 3 and w[0] > last_x and letters(w[4]) and key.startswith(letters(w[4]))
            )
            if not options:
                ok = False
                break
            last_x = options[0]
            xs.append(last_x)
        if ok:
            full = [None] * len(grid_row)
            for (c, _), x in zip(cells, xs):
                full[c] = x
            return y, full
    return None


def verify_table(table: dict, flt: dict | None, words: list[tuple]) -> dict:
    result = {"id": table["id"], "checks": {}, "errors": []}
    if flt is None:
        result["errors"].append("caption not found in the PDF")
        result["status"] = "failed"
        return result
    if flt["page"] != table["page"]:
        result["errors"].append(f"page {flt['page']} != curated {table['page']}")
    cap_extracted = re.sub(r"^Table\s+\S+\.\s*", "", flt["caption"])
    result["checks"]["caption"] = letters(cap_extracted) == letters(table["caption"])
    if not result["checks"]["caption"]:
        result["errors"].append(f"caption mismatch: PDF '{cap_extracted}'")
    body = [w for w in words if w[1] >= flt["caption_y"][1] - 1]
    grid = [table["headers"]] + table["rows"]
    positions = []
    min_y = flt["caption_y"][1] - 1
    for r, grid_row in enumerate(grid):
        pos = _row_position(grid_row, body, min_y)
        if pos is None:
            result["errors"].append(f"row {r} ({grid_row[0] or grid_row[1]!r}) not found with cells aligned left to right")
            positions.append(None)
            continue
        positions.append(pos)
        min_y = pos[0] + 2
    result["checks"]["rows_ordered_and_aligned"] = all(p is not None for p in positions)
    if not result["checks"]["rows_ordered_and_aligned"]:
        result["status"] = "failed"
        return result

    ncols = len(table["headers"])
    col_left = []
    for c in range(ncols):
        xs = [p[1][c] for p in positions if p[1][c] is not None]
        col_left.append(min(xs) if xs else None)
    bounds = []
    for c in range(ncols):
        left = col_left[c] - 2 if col_left[c] is not None else None
        right = next((col_left[k] - 2 for k in range(c + 1, ncols) if col_left[k] is not None), 1e9)
        bounds.append((left, right))
    region_bottom = flt["bbox"][3] + 1
    mismatches = []
    for r, grid_row in enumerate(grid):
        top = positions[r][0] - 2
        bottom = positions[r + 1][0] - 2 if r + 1 < len(grid) else region_bottom
        for c, cell in enumerate(grid_row):
            if not letters(cell) or bounds[c][0] is None:
                continue
            inside = sorted(
                (w for w in body if top <= w[1] < bottom and bounds[c][0] <= w[0] < bounds[c][1]),
                # baseline (bottom) order: a superscript raises a word's top, not its bottom
                key=lambda w: (round(w[3]), w[0]),
            )
            found = "".join(letters(w[4]) for w in inside)
            if found != letters(cell):
                mismatches.append({"row": r, "col": c, "expected": cell, "pdf": " ".join(w[4] for w in inside)})
    result["checks"]["cells_match"] = not mismatches
    result["cells_checked"] = sum(1 for row in grid for cell in row if letters(cell))
    if mismatches:
        result["errors"].append(f"{len(mismatches)} cell mismatches")
        result["mismatches"] = mismatches
    result["status"] = "verified" if not result["errors"] else "failed"
    return result


# ---------------------------------------------------------------------- figures


def verify_figure(figure: dict, flt: dict | None) -> dict:
    result = {"id": figure["id"], "checks": {}, "errors": []}
    if flt is None:
        result["errors"].append("caption not found in the PDF")
        result["status"] = "failed"
        return result
    if flt["page"] != figure["page"]:
        result["errors"].append(f"page {flt['page']} != curated {figure['page']}")
    cap_extracted = re.sub(r"^Figure\s+\S+\.\s*", "", flt["caption"])
    result["checks"]["caption"] = letters(cap_extracted) == letters(figure["caption"])
    if not result["checks"]["caption"]:
        result["errors"].append(f"caption mismatch: PDF '{cap_extracted}'")
    region = letters(" ".join(flt["region_text"]))
    missing = [s for s in figure["vector_text_required"] if letters(s) not in region]
    result["checks"]["vector_text"] = not missing
    if missing:
        result["errors"].append(f"figure text not found in region: {missing}")
    result["checks"]["no_prose_inside_region"] = not flt.get("prose_rows_inside")
    if flt.get("prose_rows_inside"):
        result["errors"].append(f"prose rows inside figure region: {flt['prose_rows_inside'][:3]}")
    result["vector_text_in_pdf"] = flt["region_text"]
    result["status"] = "verified" if not result["errors"] else "failed"
    return result


# --------------------------------------------------------------------- formulas


def verify_formula(formula: dict, page_text) -> dict:
    """Snippets are strings (checked on the formula's page) or {"page": n, "text": s}."""
    missing = []
    for snippet in formula.get("verify_snippets", []):
        page, text = (snippet["page"], snippet["text"]) if isinstance(snippet, dict) else (formula["page"], snippet)
        if compact(text) not in compact(page_text(page)):
            missing.append(f"p{page}: {text}")
    return {
        "id": formula["id"],
        "status": "verified" if not missing else "failed",
        "errors": [f"snippets not found: {missing}"] if missing else [],
    }


def verify_all(pdf_path: Path, extraction: Extraction, tables: list, figures: list, formulas: list) -> dict:
    import pymupdf as fitz

    report = {"tables": [], "figures": [], "formulas": [], "unexpected_floats": []}
    for table in tables:
        flt = extraction.floats.get(table["id"])
        words = float_words(pdf_path, flt["page"], flt["bbox"]) if flt else []
        report["tables"].append(verify_table(table, flt, words))
    for figure in figures:
        report["figures"].append(verify_figure(figure, extraction.floats.get(figure["id"])))
    doc = fitz.open(pdf_path)
    for formula in formulas:
        report["formulas"].append(verify_formula(formula, lambda p: doc[p - 1].get_text("text")))
    doc.close()
    curated_ids = {t["id"] for t in tables} | {f["id"] for f in figures}
    report["unexpected_floats"] = sorted(set(extraction.floats) - curated_ids)
    extracted_eq = set(extraction.equations)
    curated_eq = {f["id"] for f in formulas if f["id"].startswith("equation:")}
    report["equations_missing_curation"] = sorted(extracted_eq - curated_eq)
    report["equations_not_found_in_pdf"] = sorted(curated_eq - extracted_eq)
    summary = {}
    for kind in ("tables", "figures", "formulas"):
        items = report[kind]
        summary[kind] = {"total": len(items), "verified": sum(1 for i in items if i["status"] == "verified")}
    report["summary"] = summary
    report["all_verified"] = (
        all(v["total"] == v["verified"] for v in summary.values())
        and not report["unexpected_floats"]
        and not report["equations_missing_curation"]
        and not report["equations_not_found_in_pdf"]
    )
    return report
