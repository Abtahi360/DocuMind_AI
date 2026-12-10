"""Evaluation: retrieval metrics (no LLM needed) and end-to-end answers through the real API.

    python -m eval.run_eval --sets dev test benchmarks --out eval/results            # full run (needs GEMINI_API_KEY)
    python -m eval.run_eval --retrieval-only                                         # Recall@5 / MRR only

Every question is sent to POST /ask through FastAPI's TestClient, so HTTP status
codes (API reliability) are measured on the same code path a client uses.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from app.config import PROJECT_ROOT, Settings
from app.reasoning import ABSTAIN_ANSWER
from app.textnorm import compact

QUESTIONS = PROJECT_ROOT / "eval" / "questions"


def load_set(name: str) -> list[dict]:
    data = json.loads((QUESTIONS / f"{name}.json").read_text(encoding="utf-8"))
    for q in data["questions"]:
        q["set"] = name
    return data["questions"]


def resolve_evidence(expected: list, kb) -> list[str]:
    ids: list[str] = []
    for item in expected:
        if isinstance(item, str):
            if item in kb.by_id:
                ids.append(item)
            continue
        key = compact(item["contains"])
        for chunk in kb.chunks:
            if chunk.get("parent_id"):
                continue
            if chunk["source"]["page"] == item.get("page", chunk["source"]["page"]) or item.get("page") in chunk.get("pages", []):
                if key in compact(chunk["text"]):
                    ids.append(chunk["id"])
    return list(dict.fromkeys(ids))


def phrase_in(phrase: str, text: str) -> bool:
    return f" {compact(phrase)} " in f" {compact(text)} "


def grade(q: dict, answer: str, sources: list[dict]) -> dict:
    abstained = answer.strip() == ABSTAIN_ANSWER and not sources
    groups = q.get("must_contain_any", [])
    matched_groups = [any(phrase_in(p, answer) for p in group) for group in groups]
    forbidden = [p for p in q.get("must_not_contain", []) if phrase_in(p, answer)]
    if q["expect_abstain"]:
        correct = abstained
    else:
        correct = (not abstained) and all(matched_groups) and not forbidden
    expected_sources = q.get("expected_sources", [])
    allowed_pages = {s["page"] for s in expected_sources}

    def matches(src, exp):
        return src["page"] == exp["page"] and src["type"] == exp["type"] and (not exp.get("label") or src["label"] == exp["label"])

    citation_hit = any(matches(s, e) for s in sources for e in expected_sources) if expected_sources else not sources
    source_precision = (sum(1 for s in sources if s["page"] in allowed_pages) / len(sources)) if sources and allowed_pages else None
    return {
        "correct": correct,
        "abstained": abstained,
        "matched_groups": matched_groups,
        "forbidden_found": forbidden,
        "citation_hit": citation_hit,
        "source_precision": source_precision,
    }


def retrieval_metrics(questions: list[dict], retriever, kb, k: int = 5) -> tuple[list[dict], dict]:
    rows = []
    for q in questions:
        if q["expect_abstain"]:
            continue
        expected = resolve_evidence(q.get("expected_evidence", []), kb)
        result = retriever.retrieve(q["question"])
        ranked = result.evidence_ids
        rank = next((i + 1 for i, cid in enumerate(ranked) if cid in expected), None)
        rows.append(
            {
                "id": q["id"],
                "set": q["set"],
                "category": q["category"],
                "expected_ids": expected,
                "retrieved_ids": ranked,
                "first_relevant_rank": rank,
                f"hit@{k}": rank is not None and rank <= k,
                "reciprocal_rank": 1.0 / rank if rank else 0.0,
                "unresolved_expectation": not expected,
            }
        )
    summary = {}
    for name in sorted({r["set"] for r in rows}):
        subset = [r for r in rows if r["set"] == name]
        summary[name] = {
            "questions": len(subset),
            f"recall@{k}": round(sum(r[f"hit@{k}"] for r in subset) / len(subset), 3) if subset else None,
            "mrr": round(sum(r["reciprocal_rank"] for r in subset) / len(subset), 3) if subset else None,
        }
    return rows, summary


def run_answers(questions: list[dict], client, traces: list, sleep_s: float) -> list[dict]:
    results = []
    for q in questions:
        traces.clear()
        started = time.perf_counter()
        try:
            response = client.post("/ask", json={"question": q["question"]})
            status = response.status_code
            body = response.json()
        except Exception as exc:  # noqa: BLE001
            status, body = 0, {"error": repr(exc)}
        latency = time.perf_counter() - started
        answer = body.get("answer", "") if status == 200 else ""
        sources = body.get("sources", []) if status == 200 else []
        graded = grade(q, answer, sources) if status == 200 else {"correct": False, "abstained": False, "citation_hit": False, "source_precision": None}
        trace = traces[-1].as_dict() if traces else None
        results.append(
            {
                "id": q["id"],
                "set": q["set"],
                "category": q["category"],
                "question": q["question"],
                "expected_answer": q["expected_answer"],
                "expect_abstain": q["expect_abstain"],
                "http_status": status,
                "answer": answer,
                "sources": sources,
                "error": None if status == 200 else body,
                "latency_s": round(latency, 2),
                **graded,
                "trace": trace,
            }
        )
        print(f"[{q['id']}] http={status} correct={graded['correct']} cited={graded['citation_hit']} ({latency:.1f}s)")
        time.sleep(sleep_s)
    return results


def summarise(results: list[dict]) -> dict:
    out: dict = {}
    for name in sorted({r["set"] for r in results}):
        rs = [r for r in results if r["set"] == name]
        by_cat = defaultdict(list)
        for r in rs:
            by_cat[r["category"]].append(r)
        answered_expected = [r for r in rs if not r["expect_abstain"]]
        abst_pred = [r for r in rs if r["abstained"]]
        abst_true = [r for r in rs if r["expect_abstain"]]
        precisions = [r["source_precision"] for r in rs if r.get("source_precision") is not None]
        out[name] = {
            "questions": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 3),
            "by_category": {c: f"{sum(r['correct'] for r in v)}/{len(v)}" for c, v in sorted(by_cat.items())},
            "citation_accuracy": round(sum(r["citation_hit"] for r in answered_expected) / len(answered_expected), 3) if answered_expected else None,
            "mean_source_page_precision": round(statistics.mean(precisions), 3) if precisions else None,
            "abstention_precision": round(sum(r["expect_abstain"] for r in abst_pred) / len(abst_pred), 3) if abst_pred else None,
            "abstention_recall": round(sum(r["abstained"] for r in abst_true) / len(abst_true), 3) if abst_true else None,
            "api_http_200_rate": round(sum(r["http_status"] == 200 for r in rs) / len(rs), 3),
            "http_status_counts": {str(s): sum(r["http_status"] == s for r in rs) for s in sorted({r["http_status"] for r in rs})},
            "median_latency_s": round(statistics.median(r["latency_s"] for r in rs), 2),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", default=["dev", "test", "benchmarks"])
    parser.add_argument("--out", default=str(PROJECT_ROOT / "eval" / "results"))
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--sleep", type=float, default=float(os.getenv("EVAL_SLEEP_S", "4")))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    questions = [q for name in args.sets for q in load_set(name)]
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "duplicate question ids"
    texts = [compact(q["question"]) for q in questions]
    assert len(texts) == len(set(texts)), "the same question appears in two sets"

    from app.main import build_state

    settings = Settings.from_env()
    state = build_state(settings)
    rows, rsummary = retrieval_metrics(questions, state.retriever, state.kb)
    (out / "retrieval_results.json").write_text(json.dumps({"summary": rsummary, "questions": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("retrieval:", json.dumps(rsummary))
    if args.retrieval_only:
        return 0
    if state.answerer is None:
        blocked = {"status": "blocked", "reason": "GEMINI_API_KEY not configured; end-to-end answers were not run."}
        (out / "answers_summary.json").write_text(json.dumps(blocked, indent=2), encoding="utf-8")
        print(blocked["reason"])
        return 0

    from fastapi.testclient import TestClient

    from app.main import create_app

    traces: list = []
    original = state.answerer.answer

    def recording_answer(question):
        response, trace = original(question)
        traces.append(trace)
        return response, trace

    state.answerer.answer = recording_answer
    with TestClient(create_app(state=state)) as client:
        results = run_answers(questions, client, traces, args.sleep)
    summary = summarise(results)
    summary["_meta"] = {"llm_model": state.llm_model, "embedding_model": state.kb.manifest["embedding"]["model"], "retrieval": rsummary}
    (out / "answers.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "answers_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
