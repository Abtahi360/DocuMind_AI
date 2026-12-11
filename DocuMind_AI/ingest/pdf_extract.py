"""Layout-aware text extraction from the reference PDF with PyMuPDF.

The book is a single-column LaTeX document. Layout facts used here were measured
from the PDF itself (see README "Extraction"):

* running header in the top 40 pt, page number footer below 675 pt;
* body text ~10 pt URW Palladio, section headings 14.35 pt bold, chapter
  titles 24.8 pt, chapter numbers ~60 pt;
* captions start with a bold "Figure N.N.N." / "Table N.N.N." span (~9 pt);
* tables are below their caption, figures above theirs; matplotlib figure text
  is DejaVu, TikZ figure text is ~9 pt Palladio;
* boxes (definitions, worked examples, key ideas, summaries) are drawn as a
  dark blue or orange filled rectangle of full column width.

API page numbers are always ``page.number + 1`` (PDF page), never the printed label.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from app.textnorm import normalize_text

HEADER_MAX_Y = 40.0
FOOTER_MIN_Y = 675.0
BODY_MIN_SIZE = 9.5
HEADING_MIN_SIZE = 13.0
CHAPTER_TITLE_MIN_SIZE = 20.0
CHAPTER_NUMBER_MIN_SIZE = 40.0
BOX_FILLS = ((0.12, 0.31, 0.47), (0.87, 0.42, 0.13))  # blue (definition/example/summary), orange (key idea)

SEC_RE = re.compile(r"^((?:\d+|[A-Z])\.\d+)\s+(.+)$")
CAP_RE = re.compile(r"^(Figure|Table)\s+((?:\d+|[A-Z])\.\d+\.\d+)\.")
EQ_TAG_RE = re.compile(r"\(((?:\d+|[A-Z])\.\d+\.\d+)\)\s*$")
EXERCISE_RE = re.compile(r"^(\d+\.\d+)\s+(.*)$")
LIST_RE = re.compile(r"^\d+\.\s")
TERMINAL = (".", "!", "?", ":", ".”", ".\"", ")")
_SUPERSCRIPT = str.maketrans("0123456789+-−", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻")
_WORD = re.compile(r"[A-Za-zÀ-ÿ]+")


# --------------------------------------------------------------------------- data


@dataclass
class Row:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float
    fonts: set
    bold_lead: str  # leading bold text (may be "")
    rotated: bool = False
    n_lines: int = 1

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def palladio(self) -> bool:
        return any("Palladio" in f for f in self.fonts) and not any("DejaVu" in f for f in self.fonts)


@dataclass
class Unit:
    kind: str
    section: str
    page: int
    text: str
    title: str = ""
    label: str = ""
    pages: list[int] = field(default_factory=list)
    closed: bool = False

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "section": self.section,
            "page": self.page,
            "pages": sorted(set(self.pages or [self.page])),
            "title": self.title,
            "label": self.label,
            "text": self.text.strip(),
        }


@dataclass
class Extraction:
    integrity: dict
    toc: list
    sections: dict
    units: list[dict]
    floats: dict
    equations: dict
    pages: list[dict]
    warnings: list[str]


# ---------------------------------------------------------------------- integrity


def check_integrity(pdf_path: Path, expected_pages: int = 48) -> dict:
    import pymupdf as fitz

    pdf_path = Path(pdf_path)
    report: dict = {"path": pdf_path.name, "exists": pdf_path.is_file(), "errors": []}
    if not report["exists"]:
        report["errors"].append("file not found")
        return report
    data = pdf_path.read_bytes()
    report["bytes"] = len(data)
    report["sha256"] = hashlib.sha256(data).hexdigest()
    report["pdf_header"] = data[:5].decode("latin-1")
    if not data.startswith(b"%PDF"):
        report["errors"].append("missing %PDF header")
    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:  # noqa: BLE001
        report["errors"].append(f"cannot open: {exc}")
        return report
    report["needs_password"] = bool(doc.needs_pass)
    report["encrypted"] = bool(doc.is_encrypted)
    report["page_count"] = doc.page_count
    if doc.needs_pass:
        report["errors"].append("PDF is password protected")
    if doc.page_count != expected_pages:
        report["errors"].append(f"expected {expected_pages} pages, found {doc.page_count}")
    report["metadata"] = {k: v for k, v in (doc.metadata or {}).items() if v}
    report["empty_pages"] = [p.number + 1 for p in doc if not p.get_text("text").strip()]
    report["raster_images"] = sum(len(p.get_images(full=True)) for p in doc)
    report["page_labels"] = [p.get_label() for p in doc]
    report["ok"] = not report["errors"]
    doc.close()
    return report


# ------------------------------------------------------------------------- rows


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or "Bold" in span["font"]


def _span_text(span: dict, base_origin: float | None = None, base_size: float | None = None) -> str:
    text = span["text"]
    raised = (
        base_origin is not None
        and span["size"] < 0.85 * base_size
        and span["origin"][1] < base_origin - 0.2 * base_size
        and len(text.strip()) <= 3
    )
    if (span["flags"] & 1 or raised) and text.strip():  # superscript
        core = text.strip()
        if all(ch in "0123456789+-−" for ch in core):
            return core.translate(_SUPERSCRIPT)
        return "^" + core
    return text


def _join_spans(spans: list[dict]) -> tuple[str, str]:
    out = ""
    lead = ""
    lead_open = True
    prev = None
    main = max(spans, key=lambda s: (s["size"], len(s["text"])))
    for span in spans:
        text = _span_text(span, main["origin"][1], main["size"])
        if prev is not None:
            gap = span["bbox"][0] - prev["bbox"][2]
            if gap > 0.15 * span["size"] and not out.endswith(" ") and not text.startswith(" "):
                out += " "
        out += text
        if lead_open:
            if _is_bold(span):
                lead = out
            elif text.strip():
                lead_open = False
        prev = span
    return out, lead


def page_rows(page) -> list[Row]:
    """Text lines of a page grouped into visual rows (same baseline)."""
    data = page.get_text("dict")
    lines = []
    for block in data["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            rotated = abs(line["dir"][0] - 1.0) > 0.01
            if not rotated:
                spans.sort(key=lambda s: s["bbox"][0])
            text, lead = _join_spans(spans)
            x0, y0, x1, y1 = line["bbox"]
            size = max(s["size"] for s in spans)
            lines.append(Row(page.number + 1, x0, y0, x1, y1, text, size, {s["font"] for s in spans}, lead, rotated))
    lines.sort(key=lambda r: (round(r.cy, 0), r.x0))
    rows: list[Row] = []
    for line in lines:
        target = None
        for row in rows[-4:]:
            if not row.rotated and not line.rotated and abs(row.cy - line.cy) < 0.35 * max(line.size, 6) and (
                line.x0 >= row.x1 - 1 or line.x1 <= row.x0 + 1
            ):
                target = row
                break
        if target is None:
            rows.append(line)
            continue
        if line.x0 >= target.x1 - 1:
            target.text = target.text + " " + line.text
        else:
            target.text = line.text + " " + target.text
            target.bold_lead = line.bold_lead
        target.x0, target.x1 = min(target.x0, line.x0), max(target.x1, line.x1)
        target.y0, target.y1 = min(target.y0, line.y0), max(target.y1, line.y1)
        target.size = max(target.size, line.size)
        target.fonts |= line.fonts
        target.n_lines += line.n_lines
    rows.sort(key=lambda r: (r.y0, r.x0))
    return rows


def body_left(rows: list[Row]) -> float:
    xs = Counter(round(r.x0) for r in rows if BODY_MIN_SIZE <= r.size < HEADING_MIN_SIZE and r.palladio and r.n_lines == 1)
    frequent = [x for x, n in xs.items() if n >= 2]
    if frequent:
        return float(min(frequent))
    return float(xs.most_common(1)[0][0]) if xs else 54.0


def is_prose_row(row: Row) -> bool:
    return row.palladio and BODY_MIN_SIZE <= row.size < HEADING_MIN_SIZE and not row.rotated


def is_heading(row: Row) -> bool:
    return HEADING_MIN_SIZE <= row.size < CHAPTER_TITLE_MIN_SIZE and bool(row.bold_lead)


def box_rects(page) -> list[tuple[float, float, float, float]]:
    width = page.rect.width
    boxes = []
    for drawing in page.get_drawings():
        fill = drawing.get("fill")
        rect = drawing["rect"]
        if not fill or rect.width < 0.75 * (width - 100) or rect.height < 12:
            continue
        if any(all(abs(a - b) < 0.03 for a, b in zip(fill, ref)) for ref in BOX_FILLS):
            if rect.y0 < 1 and rect.height > 200:  # cover page banner
                continue
            boxes.append((rect.x0, rect.y0, rect.x1, rect.y1))
    boxes.sort(key=lambda b: b[1])
    merged: list[list[float]] = []
    for box in boxes:
        if merged and box[1] <= merged[-1][3] + 1.5:
            merged[-1][3] = max(merged[-1][3], box[3])
        else:
            merged.append(list(box))
    return [tuple(b) for b in merged]


def white_rects(page) -> list:
    out = []
    for drawing in page.get_drawings():
        fill = drawing.get("fill")
        rect = drawing["rect"]
        if fill and all(c > 0.99 for c in fill) and 60 < rect.width < 0.75 * page.rect.width and rect.height > 40:
            out.append((rect.x0, rect.y0, rect.x1, rect.y1))
    return out


def h_rules(page) -> list[float]:
    ys = []
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if rect.height <= 1.5 and rect.width >= 60 and rect.y0 > HEADER_MAX_Y:
            ys.append(rect.y0)
    return sorted(ys)


def _in_box(row: Row, boxes) -> int | None:
    for index, box in enumerate(boxes):
        if box[1] - 1 <= row.cy <= box[3] + 1:
            return index
    return None


# ------------------------------------------------------------------- dehyphenate


class Dehyphenator:
    def __init__(self) -> None:
        self.words: set[str] = set()
        self.compounds: set[str] = set()

    def learn(self, text: str) -> None:
        for match in re.finditer(r"[A-Za-zÀ-ÿ]+(?:-[A-Za-zÀ-ÿ]+)*", text):
            token = match.group(0).lower()
            if "-" in token:
                self.compounds.add(token)
                self.words.update(token.split("-"))
            else:
                self.words.add(token)

    def join(self, left: str, right: str) -> str:
        """Join two consecutive lines of the same paragraph."""
        left = left.rstrip()
        right = right.lstrip()
        if not left:
            return right
        if left.endswith("–") or left.endswith("—"):
            return left + right
        if left.endswith("-") and len(left) > 1 and left[-2].isalpha() and right[:1].isalpha():
            head = re.search(r"([A-Za-zÀ-ÿ]+)-$", left)
            tail = re.match(r"([A-Za-zÀ-ÿ]+)", right)
            if head and tail:
                a, b = head.group(1).lower(), tail.group(1).lower()
                if (a + b) in self.words:
                    return left[:-1] + right
                if f"{a}-{b}" in self.compounds or right[0].isupper():
                    return left + right
                if len(a) >= 3 and len(b) >= 3 and a in self.words and b in self.words:
                    return left + right
                return left[:-1] + right
        return left + " " + right


# ----------------------------------------------------------------------- extract


def _toc_sections(toc: list) -> tuple[dict, list, list]:
    """Section labels from the PDF outline (bookmarks)."""
    sections: dict[str, str] = {}
    chapters: list[tuple[str, str]] = []
    level2: list[tuple[str, str]] = []  # (chapter number, title) in order
    chapter_number = None
    letters = iter("ABCDEFGH")
    numeric = 0
    for entry in toc:
        level, title = entry[0], normalize_text(entry[1])
        if level == 1:
            if title.startswith("Practical Guide"):
                chapter_number = next(letters)
            else:
                numeric += 1
                chapter_number = str(numeric)
            chapters.append((chapter_number, title))
            sections[chapter_number] = f"{chapter_number} {title}"
        elif level == 2 and chapter_number:
            level2.append((chapter_number, title))
    counters: Counter = Counter()
    for chapter_number, title in level2:
        if title == "Exercises":
            sections[f"{chapter_number}.ex"] = f"Chapter {chapter_number} Exercises"
            continue
        counters[chapter_number] += 1
        number = f"{chapter_number}.{counters[chapter_number]}"
        sections[number] = f"{number} {title}"
    return sections, chapters, level2


def extract(pdf_path: Path, equation_texts: dict | None = None) -> Extraction:
    import pymupdf as fitz

    equation_texts = equation_texts or {}
    integrity = check_integrity(pdf_path)
    doc = fitz.open(pdf_path)
    toc = doc.get_toc(simple=True)
    sections, chapters, _ = _toc_sections(toc)
    warnings: list[str] = []

    page_data = []
    dehyph = Dehyphenator()
    for page in doc:
        rows = page_rows(page)
        rows = [r for r in rows if r.y1 > HEADER_MAX_Y]
        rows = [r for r in rows if not (r.y0 > FOOTER_MIN_Y and re.fullmatch(r"[0-9ivxlc]+", r.text.strip()))]
        for row in rows:
            dehyph.learn(row.text)
        page_data.append((page, rows))

    units: list[Unit] = []
    floats: dict[str, dict] = {}
    equations: dict[str, dict] = {}
    page_reports: list[dict] = []
    chapter_index = -1
    chapter_number = ""
    section = "Front matter"
    open_unit: Unit | None = None  # paragraph that may continue (across floats / pages)
    last_box_unit: Unit | None = None
    detected_sections: list[str] = []
    last_prose_row: Row | None = None
    crossed_zone = False
    last_was_equation = False

    for page, rows in page_data:
        number = page.number + 1
        report = {"page": number, "label": page.get_label(), "rows": len(rows), "floats": [], "units": 0, "excluded_rows": 0}
        if number in (3, 4):  # table of contents: navigation only
            report["skipped"] = "table of contents"
            page_reports.append(report)
            continue
        if number == 1:
            text = " ".join(r.text for r in rows)
            units.append(Unit("front_matter", "Front matter", 1, normalize_text(text), title="Title page", pages=[1]))
            report["units"] = 1
            page_reports.append(report)
            continue
        if number == 2:
            section = "Preface"

        left = body_left(rows)
        boxes = box_rects(page)
        whites = white_rects(page)
        rules = h_rules(page)

        # ---- floats (captions) -------------------------------------------------
        zones: list[tuple[float, float]] = []
        captions = []
        for i, row in enumerate(rows):
            match = CAP_RE.match(row.text.strip())
            if match and row.bold_lead.strip().startswith(match.group(1)) and row.size < BODY_MIN_SIZE + 0.2:
                captions.append((i, match.group(1).lower(), match.group(2)))
        caption_rows = {i for i, _, _ in captions}
        for i, kind, label in captions:
            cap = rows[i]
            cap_end = i
            while (
                cap_end + 1 < len(rows)
                and rows[cap_end + 1].size < BODY_MIN_SIZE
                and rows[cap_end + 1].y0 - rows[cap_end].y1 < 4
                and cap_end + 1 not in caption_rows
                and kind == "figure"
            ):
                cap_end += 1
            caption_text = normalize_text(" ".join(rows[k].text for k in range(i, cap_end + 1)))
            if kind == "figure":
                top = HEADER_MAX_Y
                for k in range(i - 1, -1, -1):
                    row = rows[k]
                    if is_prose_row(row) or is_heading(row) or k in caption_rows or row.size >= CHAPTER_TITLE_MIN_SIZE:
                        top = row.y1
                        break
                for box in boxes:
                    if box[3] <= cap.y0 and box[3] > top:
                        top = box[3]
                for white in whites:
                    if white[3] <= cap.y0 + 2 and white[1] >= top - 2:
                        top = min(top, white[1] - 0.5)
                bottom = rows[cap_end].y1
                region = (top + 0.5, bottom)
                inner = [r for r in rows if region[0] <= r.cy <= cap.y0 - 0.5]
            else:
                bottom = cap.y1
                stop = page.rect.height
                for k in range(i + 1, len(rows)):
                    row = rows[k]
                    if (
                        is_heading(row)
                        or k in caption_rows
                        or _in_box(row, boxes) is not None
                        or (is_prose_row(row) and row.n_lines == 1 and row.x0 <= left + 16)
                    ):
                        stop = row.y0
                        break
                    bottom = row.y1
                for rule in rules:
                    if cap.y1 < rule < stop:
                        bottom = max(bottom, rule)
                region = (cap.y0 - 0.5, bottom + 0.5)
                inner = [r for r in rows if cap.y1 < r.cy <= region[1]]
            zones.append(region)
            key = f"{kind}:{label}"
            floats[key] = {
                "id": key,
                "kind": kind,
                "label": f"{kind.capitalize()} {label}",
                "number": label,
                "page": number,
                "caption": caption_text,
                "bbox": [0.0, round(region[0], 1), round(page.rect.width, 1), round(region[1], 1)],
                "caption_y": [round(cap.y0, 1), round(rows[cap_end].y1, 1)],
                "region_text": [normalize_text(r.text) for r in inner],
                "prose_rows_inside": [r.text for r in inner if is_prose_row(r) and kind == "figure"],
            }
            report["floats"].append(key)

        def in_zone(row: Row) -> bool:
            return any(z[0] <= row.cy <= z[1] for z in zones)

        # ---- equations -----------------------------------------------------------
        eq_rows: dict[int, str] = {}  # row index -> equation number (first row of the zone)
        eq_skip: set[int] = set()
        for i, row in enumerate(rows):
            match = EQ_TAG_RE.search(row.text)
            if not match or row.x1 < page.rect.width * 0.75 or in_zone(row):
                continue
            label = match.group(1)
            zone = [
                k
                for k, other in enumerate(rows)
                if row.y0 - 16 <= other.cy <= row.y1 + 12 and other.x0 > left + 20 and not in_zone(other)
            ]
            zone = sorted(set(zone) | {i})
            raw = " ".join(rows[k].text for k in zone)
            display = equation_texts.get(f"equation:{label}") or normalize_text(EQ_TAG_RE.sub("", raw))
            eq_rows[zone[0]] = label
            eq_skip.update(zone[1:])
            equations[f"equation:{label}"] = {
                "id": f"equation:{label}",
                "label": f"Equation {label}",
                "page": number,
                "section": section,
                "raw_text": normalize_text(raw),
                "display": display,
            }

        # ---- walk rows in reading order --------------------------------------------
        box_units: dict[int, Unit] = {}
        for i, row in enumerate(rows):
            if i in caption_rows or in_zone(row):
                report["excluded_rows"] += 1
                crossed_zone = True
                continue
            if i in eq_skip:
                continue
            text = normalize_text(row.text, join_thousands=True)
            if i in eq_rows:
                label = eq_rows[i]
                text = f"[Equation ({label})] {equations[f'equation:{label}']['display']}"

            # chapter openings
            if row.size >= CHAPTER_NUMBER_MIN_SIZE:
                chapter_index += 1
                chapter_number = chapters[chapter_index][0] if chapter_index < len(chapters) else row.text.strip()
                section = sections.get(chapter_number, f"{chapter_number}")
                if open_unit:
                    open_unit.closed = True
                open_unit = None
                continue
            if row.size >= CHAPTER_TITLE_MIN_SIZE:
                continue
            if is_heading(row):
                heading = normalize_text(row.text)
                match = SEC_RE.match(heading)
                if match:
                    section = sections.get(match.group(1), heading)
                    detected_sections.append(match.group(1))
                    if section != heading and normalize_text(section).replace("–", "-") != heading.replace("–", "-"):
                        warnings.append(f"p{number}: heading '{heading}' differs from bookmark '{section}'")
                elif heading.lower() == "exercises":
                    section = sections.get(f"{chapter_number}.ex", f"Chapter {chapter_number} Exercises")
                    detected_sections.append(f"{chapter_number}.ex")
                else:
                    warnings.append(f"p{number}: unrecognised heading '{heading}'")
                if open_unit:
                    open_unit.closed = True
                open_unit = None
                continue

            box_index = _in_box(row, boxes)
            if box_index is not None:
                unit = box_units.get(box_index)
                if unit is None:
                    first = text
                    box_top = boxes[box_index][1]
                    if first.startswith("Definition"):
                        m = re.match(r"Definition\s+((?:\d+|[A-Z])\.\d+\.\d+)\s*\(", first)
                        title = ""
                        if m:
                            depth, chars = 1, []
                            for ch in first[m.end():]:
                                depth += (ch == "(") - (ch == ")")
                                if depth == 0:
                                    break
                                chars.append(ch)
                            title = "".join(chars)
                        unit = Unit("definition", section, number, "", title=title, label=f"Definition {m.group(1)}" if m else "")
                    elif first.startswith("Worked Example"):
                        unit = Unit("worked_example", section, number, "", title=first.split(":", 1)[1].strip() if ":" in first else "")
                    elif first.startswith("Key Idea"):
                        unit = Unit("key_idea", section, number, "", title="Key Idea")
                    elif first.startswith("Chapter Summary"):
                        unit = Unit("summary", section, number, "", title=f"Chapter {chapter_number} Summary")
                    elif box_top < 60 and last_box_unit is not None:
                        unit = last_box_unit  # box continued from the previous page
                    else:
                        unit = Unit("key_idea", section, number, "", title=normalize_text(row.bold_lead) or "Note")
                    if unit is not last_box_unit:
                        units.append(unit)
                    box_units[box_index] = unit
                    last_box_unit = unit
                    if open_unit:
                        open_unit.closed = True
                    open_unit = None
                if number not in unit.pages:
                    unit.pages.append(number)
                if unit.kind == "summary" and text.startswith("Chapter Summary"):
                    unit.text = "Chapter Summary:"
                    continue
                if text.startswith("•") or i in eq_rows:
                    unit.text = (unit.text + "\n" + text).strip()
                else:
                    unit.text = dehyph.join(unit.text, text) if unit.text else text
                continue

            if not is_prose_row(row) and i not in eq_rows:
                if row.palladio and row.size >= 8.5 and row.x0 <= left + 30:
                    pass  # small prose (e.g. reference list) is still text
                else:
                    report["excluded_rows"] += 1
                    continue

            starts_new = False
            kind, title, label = "paragraph", "", ""
            lead = normalize_text(row.bold_lead).strip()
            ex = EXERCISE_RE.match(text)
            if section.endswith("Exercises") and ex and lead.startswith(ex.group(1)):
                starts_new, kind, label = True, "exercise", f"Exercise {ex.group(1)}"
            elif lead and lead.endswith(".") and row.x0 <= left + 3 and len(lead) < 80:
                starts_new, kind, title = True, "term", lead.rstrip(".")
            elif LIST_RE.match(text) and row.x0 > left + 3:
                if open_unit and open_unit.kind == "list" and not open_unit.closed:
                    open_unit.text += "\n" + text
                    if number not in open_unit.pages:
                        open_unit.pages.append(number)
                    last_prose_row, crossed_zone, last_was_equation = row, False, False
                    continue
                starts_new, kind, title = True, "list", "Checklist"
            elif text.startswith("•") and row.x0 > left + 3:
                if open_unit and not open_unit.closed and (open_unit.kind == "list" or open_unit.text.rstrip().endswith(":")):
                    open_unit.kind = "list"
                    open_unit.text += "\n" + text
                    if number not in open_unit.pages:
                        open_unit.pages.append(number)
                    last_prose_row, crossed_zone, last_was_equation = row, False, False
                    continue
                starts_new, kind, title = True, "list", "List"
            elif open_unit is None or open_unit.closed:
                starts_new = True
            elif open_unit.kind in ("exercise", "list") and row.x0 > left + 3:
                starts_new = False  # wrapped exercise / checklist line
            elif row.x0 >= left + 8 and i not in eq_rows:
                starts_new = True  # paragraph indent
            elif i in eq_rows or last_was_equation or last_prose_row is None:
                starts_new = False
            elif last_prose_row.page == number and not crossed_zone:
                # same page, nothing in between: a normal line gap (~2.5 pt) continues the paragraph
                starts_new = row.y0 - last_prose_row.y1 > 6.5 and not open_unit.text.rstrip().endswith(":")
            else:
                # across a page break or a float: continue only an unfinished sentence
                starts_new = open_unit.text.rstrip().endswith((".", "!", "?", ".”"))

            if starts_new:
                if open_unit:
                    open_unit.closed = True
                open_unit = Unit(kind, section, number, text, title=title, label=label, pages=[number])
                units.append(open_unit)
            else:
                if number not in open_unit.pages:
                    open_unit.pages.append(number)
                if i in eq_rows or last_was_equation:
                    open_unit.text += "\n" + text
                elif open_unit.kind == "list" and LIST_RE.match(text):
                    open_unit.text += "\n" + text
                else:
                    open_unit.text = dehyph.join(open_unit.text, text)
            last_prose_row = row
            if i in eq_rows:
                zone_bottom = max([row.y1] + [rows[k].y1 for k in eq_skip if abs(rows[k].cy - row.cy) < 30])
                last_prose_row = Row(row.page, row.x0, row.y0, row.x1, zone_bottom, "", row.size, row.fonts, "")
            crossed_zone = False
            last_was_equation = i in eq_rows
        report["units"] = sum(1 for u in units if u.page == number)
        page_reports.append(report)

    doc.close()
    expected = [k for k in sections if "." in k]
    missing = [k for k in expected if k not in detected_sections]
    if missing:
        warnings.append(f"sections in bookmarks but not detected in text: {missing}")
    out_units = [u.as_dict() for u in units if u.text.strip()]
    return Extraction(
        integrity=integrity,
        toc=toc,
        sections=sections,
        units=out_units,
        floats=floats,
        equations=equations,
        pages=page_reports,
        warnings=warnings,
    )


def float_words(pdf_path: Path, page_number: int, bbox: list[float]) -> list[tuple]:
    """Words (x0, y0, x1, y1, text) inside a float region, for verification."""
    import pymupdf as fitz

    doc = fitz.open(pdf_path)
    page = doc[page_number - 1]
    words = page.get_text("words", clip=fitz.Rect(*bbox))
    doc.close()
    return [(w[0], w[1], w[2], w[3], w[4]) for w in words]
