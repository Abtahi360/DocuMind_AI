"""Checks on the real PDF (skipped when the book is not available locally)."""

import json

import pytest

from conftest import CURATED, PDF

pytestmark = pytest.mark.skipif(not PDF.is_file(), reason="reference PDF not available")


@pytest.fixture(scope="module")
def extraction():
    from ingest.curated import load_curated
    from ingest.pdf_extract import extract

    _, _, formulas = load_curated(CURATED)
    return extract(PDF, {f["id"]: f["display"] for f in formulas if f["id"].startswith("equation:")})


@pytest.fixture(scope="module")
def curation(extraction):
    from ingest.curated import load_curated, verify_all

    tables, figures, formulas = load_curated(CURATED)
    return verify_all(PDF, extraction, tables, figures, formulas)


def unit_texts(extraction):
    return [u["text"] for u in extraction.units]


def find_unit(extraction, needle):
    hits = [u for u in extraction.units if needle in u["text"]]
    assert hits, f"no unit contains {needle!r}"
    return hits[0]


def test_integrity(extraction):
    integrity = extraction.integrity
    assert integrity["ok"] and integrity["page_count"] == 48
    assert not integrity["needs_password"]
    assert integrity["page_labels"][4] == "1"  # PDF page 5 is printed page 1


def test_all_sections_detected(extraction):
    assert not [w for w in extraction.warnings if "not detected" in w]
    assert extraction.sections["7.1"] == "7.1 Decision Trees"
    assert extraction.sections["3.ex"] == "Chapter 3 Exercises"


def test_all_floats_found_on_the_right_pages(extraction):
    tables = json.loads((CURATED / "tables.json").read_text(encoding="utf-8"))["tables"]
    figures = json.loads((CURATED / "figures.json").read_text(encoding="utf-8"))["figures"]
    expected = {t["id"]: t["page"] for t in tables} | {f["id"]: f["page"] for f in figures}
    found = {k: v["page"] for k, v in extraction.floats.items()}
    assert found == expected
    assert len(tables) == 15 and len(figures) == 18


def test_curated_data_verifies_against_pdf(curation):
    failures = [(i["id"], i["errors"]) for kind in ("tables", "figures", "formulas") for i in curation[kind] if i["status"] != "verified"]
    assert not failures
    assert curation["all_verified"]


def test_equations_extracted(extraction):
    assert set(extraction.equations) == {"equation:2.2.1", "equation:2.3.1", "equation:3.1.1", "equation:4.1.1"}
    assert extraction.equations["equation:2.2.1"]["page"] == 11


def test_headers_footers_and_figure_text_removed(extraction):
    texts = "\n".join(unit_texts(extraction))
    assert "CHAPTER 3 LINEAR" not in texts and "PROBABILITY AND UNCERTAINTY" not in texts
    assert "Observations" not in texts  # matplotlib legend of Figure 3.2.1
    assert "Income above 40k?" not in texts  # TikZ text of Figure 7.1.1
    assert "Round 1" not in texts


def test_dehyphenation_and_thousands(extraction):
    texts = "\n".join(unit_texts(extraction))
    assert "neigh- bours" not in texts and "neighbours" in texts
    assert "k-nearest neighbours" in texts
    assert "10000 people" in texts


def test_paragraph_continues_across_page_and_float(extraction):
    unit = find_unit(extraction, "only a few hyperparameters really matter")
    assert unit["page"] == 26 and 27 in unit["pages"]
    assert unit["text"].startswith("Random search.")


def test_box_continues_across_pages(extraction):
    unit = find_unit(extraction, "strong default for tabular data")
    assert unit["kind"] == "definition" and unit["label"] == "Definition 7.2.1" and unit["pages"] == [34, 35]


def test_units_are_typed(extraction):
    kinds = {u["kind"] for u in extraction.units}
    assert {"definition", "worked_example", "key_idea", "summary", "term", "exercise", "paragraph"} <= kinds
    ex = [u for u in extraction.units if u["label"] == "Exercise 3.1"][0]
    assert ex["section"] == "Chapter 3 Exercises" and ex["page"] == 19 and "70 m²" in ex["text"]
    worked = [u for u in extraction.units if u["kind"] == "worked_example"]
    assert len(worked) == 10
    house = [u for u in worked if u["title"] == "Reading a fitted model"][0]
    assert house["page"] == 16 and "residual is +15" in house["text"]


def test_equation_kept_inside_its_definition(extraction):
    unit = find_unit(extraction, "[Equation (2.2.1)]")
    assert unit["kind"] == "definition" and "Bayes" in unit["title"]


def test_lists_and_titles(extraction):
    checklist = find_unit(extraction, "1. State the prediction target")
    assert checklist["kind"] == "list" and "6. Tune hyperparameters" in checklist["text"]
    assert "modelling; respect time order" in checklist["text"]
    reading = find_unit(extraction, "Pattern Recognition and Machine Learning")
    assert reading["kind"] == "list" and "Deep Learning" in reading["text"]
    titles = {u["title"] for u in extraction.units if u["kind"] == "definition"}
    assert "Gaussian (normal) distribution" in titles and "Softmax (multinomial) regression" in titles


def test_real_hyphens_kept_and_superscripts(extraction):
    texts = "\n".join(unit_texts(extraction))
    assert "gradient-descent step" in texts and "gradientdescent" not in texts
    assert "R²" in texts


def test_table_rows_not_in_prose(extraction):
    texts = "\n".join(unit_texts(extraction))
    assert "6.5210" not in texts and "Distance to centre (km)" not in texts


def test_equation_followed_by_new_line(extraction):
    unit = find_unit(extraction, "[Equation (3.1.1)]")
    assert "\nWith several features" in unit["text"]