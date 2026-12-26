from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.rag.auditor import _extract_valid_citations, audit_query
from src.retrieval.hybrid_store import hybrid_search

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"


def load_dataset() -> list[dict]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


# --- Deterministic Unit Tests (Zero LLM Cost, Fast CI Gate) ---

def test_citation_extractor_accepts_grounded_and_flags_hallucinated():
    chunks = [{"doc_id": "lease_001", "clause_ref": "Section 4.2 Termination", "content": "..."}]
    answer = (
        "Tenant must give 90 days notice [lease_001 | Section 4.2 Termination]. "
        "Deposit is forfeited [fake_doc | Section 9.9]."
    )
    valid, invalid = _extract_valid_citations(answer, chunks)
    assert valid == [{"doc_id": "lease_001", "clause_ref": "Section 4.2 Termination"}]
    assert invalid == ["[fake_doc | Section 9.9]"]


def test_audit_query_abstains_when_no_chunks():
    res = audit_query("What is the pet policy?", [])
    assert res["abstained"] is True
    assert res["citations"] == []
    assert res["invalid_citations"] == []


# --- Integration Eval Gate (Hits Live DB + Gemini) ---

@pytest.mark.integration
def test_golden_dataset_eval():
    cases = load_dataset()
    top_k = 5
    recall_hits = 0
    answerable_count = 0
    abstention_correct = 0
    abstention_total = 0
    citation_valid_count = 0
    latencies: list[float] = []
    tokens: list[int] = []

    for case in cases:
        chunks = hybrid_search(query=case["query"], top_k=top_k)
        result = audit_query(query=case["query"], chunks=chunks)

        latencies.append(result["metrics"]["latency_ms"])
        tokens.append(result["metrics"]["total_tokens"])

        if case["should_abstain"]:
            abstention_total += 1
            if result["abstained"]:
                abstention_correct += 1
        else:
            answerable_count += 1
            retrieved_pairs = {(c["doc_id"], c["clause_ref"]) for c in chunks}
            if (case["expected_doc_id"], case["expected_clause_ref"]) in retrieved_pairs:
                recall_hits += 1
            if result["citations"] and not result["invalid_citations"] and not result["abstained"]:
                citation_valid_count += 1

    recall_at_k = recall_hits / max(answerable_count, 1)
    citation_acc = citation_valid_count / max(answerable_count, 1)
    abstention_rate = abstention_correct / max(abstention_total, 1)
    avg_latency = round(sum(latencies) / max(len(latencies), 1), 1)
    avg_tokens = round(sum(tokens) / max(len(tokens), 1), 1)

    print(
        f"\n--- EVAL SUMMARY ---\n"
        f"Recall@{top_k}: {recall_at_k:.2f} | "
        f"Citation Accuracy: {citation_acc:.2f} | "
        f"Abstention Rate: {abstention_rate:.2f} | "
        f"Avg Latency: {avg_latency} ms | "
        f"Avg Tokens: {avg_tokens}"
    )

    assert recall_at_k >= 1.0, f"Recall@{top_k} below threshold: {recall_at_k}"
    assert abstention_rate >= 1.0, f"Abstention rate below threshold: {abstention_rate}"
    assert citation_acc >= 0.66, f"Citation accuracy below threshold: {citation_acc}"