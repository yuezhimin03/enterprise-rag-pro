from __future__ import annotations
import json
from pathlib import Path
from .models import UserContext
from .pipeline import RAGPipeline

def recall_at_k(retrieved_doc_ids: list[str], expected: set[str], k: int) -> float:
    if not expected: return 0.0
    return len(set(retrieved_doc_ids[:k]) & expected) / len(expected)

def reciprocal_rank(retrieved_doc_ids: list[str], expected: set[str]) -> float:
    for i, d in enumerate(retrieved_doc_ids, start=1):
        if d in expected:
            return 1.0 / i
    return 0.0

def evaluate(pipeline: RAGPipeline, cases: list[dict]) -> dict:
    """Metrics over a small self-built labelled set (honest labelling:
    authored alongside the sample docs, NOT a production benchmark).
    Answerable cases drive Recall@k/MRR/citation metrics; should-refuse
    cases drive refusal accuracy."""
    answerable = [c for c in cases if not c.get("should_refuse")]
    refusals = [c for c in cases if c.get("should_refuse")]
    agg = {"recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr": 0.0,
           "citation_coverage": 0.0, "citation_hit": 0.0}
    details = []
    for case in answerable:
        user = UserContext(department=case.get("department", "综合"),
                           roles=tuple(case.get("roles", ["employee"])))
        ranked = pipeline.search(case["question"], user, top_k=5)
        doc_ids = [r.chunk.doc_id for r in ranked]
        expected = set(case["expected_doc_ids"])
        ans = pipeline.ask(case["question"], user)
        chunk_to_doc = {r.chunk.chunk_id: r.chunk.doc_id for r in ranked}
        cited_docs = {chunk_to_doc[c] for c in ans.citations if c in chunk_to_doc}
        hit = 1.0 if (cited_docs & expected) else 0.0
        row = {"id": case["id"], "question": case["question"], "expected": sorted(expected),
               "retrieved": doc_ids, "refused": ans.refused,
               "recall@1": recall_at_k(doc_ids, expected, 1),
               "recall@3": recall_at_k(doc_ids, expected, 3),
               "recall@5": recall_at_k(doc_ids, expected, 5),
               "rr": reciprocal_rank(doc_ids, expected),
               "citation_coverage": ans.citation_coverage, "citation_hit": hit}
        details.append(row)
        agg["recall@1"] += row["recall@1"]; agg["recall@3"] += row["recall@3"]
        agg["recall@5"] += row["recall@5"]; agg["mrr"] += row["rr"]
        agg["citation_coverage"] += row["citation_coverage"]; agg["citation_hit"] += hit
    n = max(len(answerable), 1)
    metrics = {k: round(v / n, 4) for k, v in agg.items()}
    correct_refusals = 0
    for case in refusals:
        user = UserContext(department=case.get("department", "综合"),
                           roles=tuple(case.get("roles", ["employee"])))
        ans = pipeline.ask(case["question"], user)
        correct_refusals += 1 if ans.refused else 0
        details.append({"id": case["id"], "question": case["question"],
                        "should_refuse": True, "refused": ans.refused})
    # also count false refusals on answerable cases
    false_refusals = sum(1 for d in details if d.get("refused") and not d.get("should_refuse"))
    metrics["refusal_accuracy"] = round(correct_refusals / max(len(refusals), 1), 4)
    metrics["false_refusal_rate"] = round(false_refusals / n, 4)
    return {"dataset": "self-built small labelled set (sample docs are fictional)",
            "total_cases": len(cases), "answerable_cases": len(answerable),
            "refusal_cases": len(refusals), "metrics": metrics, "details": details}

def load_cases(path: str | Path) -> list[dict]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases
