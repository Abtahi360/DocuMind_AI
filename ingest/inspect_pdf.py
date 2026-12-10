"""Write human-checkable views of the extraction: float crops (PNG) and a per-page unit dump.

    python -m ingest.inspect_pdf --pdf data/Machine_Learning_Essentials.pdf --out outputs/inspection
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import PROJECT_ROOT

from .curated import load_curated
from .pdf_extract import extract


def main(argv: list[str] | None = None) -> int:
    import pymupdf as fitz

    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default=str(PROJECT_ROOT / "data" / "Machine_Learning_Essentials.pdf"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "inspection"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    (out / "floats").mkdir(parents=True, exist_ok=True)
    _, _, formulas = load_curated(PROJECT_ROOT / "data" / "curated")
    extraction = extract(Path(args.pdf), {f["id"]: f["display"] for f in formulas if f["id"].startswith("equation:")})
    doc = fitz.open(args.pdf)
    for key, flt in extraction.floats.items():
        page = doc[flt["page"] - 1]
        clip = fitz.Rect(*flt["bbox"])
        page.get_pixmap(clip=clip, dpi=110).save(str(out / "floats" / f"{key.replace(':', '_')}.png"))
    doc.close()
    lines = []
    for unit in extraction.units:
        lines.append(f"### p{unit['page']} [{unit['kind']}] {unit['section']} | {unit['title'] or unit['label']}")
        lines.append(unit["text"])
        lines.append("")
    (out / "units.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "warnings.json").write_text(json.dumps(extraction.warnings, indent=2), encoding="utf-8")
    print(f"{len(extraction.units)} units, {len(extraction.floats)} floats, {len(extraction.warnings)} warnings -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
