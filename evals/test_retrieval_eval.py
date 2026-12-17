import json
import pytest
from src.retrieval.hybrid_store import HybridStore

TEST_DSN = "postgresql://poc_user:poc_password@db:5432/poc_db"


def test_hybrid_rrf_ranking_exact_clause_boost():
    """Verifies that exact keyword matches (Clause 4.2) rank #1 even with dummy embeddings."""
    store = HybridStore(TEST_DSN)
    store.init_schema()

    dummy_vec = [0.01] * 768
    store.upsert_chunk("LEASE-01", "Clause 4.2", "Annual base rent escalation cap is 3%.", dummy_vec)
    store.upsert_chunk("LEASE-01", "Section 11.1", "Tenant must provide 90 days written notice.", dummy_vec)

    with open("evals/golden_dataset.json") as f:
        cases = json.load(f)

    results = store.hybrid_search(cases[0]["query"], dummy_vec, top_k=2)
    assert len(results) >= 1
    assert results[0]["clause_ref"] == cases[0]["expected_clause_ref"]