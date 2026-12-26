# poc-01-hybrid-rag-auditor

A **Citation-Enforced Hybrid Enterprise RAG Auditor** built on [`ai-architect-poc-template`](https://github.com/kiran2906/ai-architect-poc-template). Designed for regulated enterprise documents (commercial leases, compliance policies, contracts), it combines structural section-aware chunking, hybrid `pgvector` + `tsvector` Reciprocal Rank Fusion (RRF) retrieval, prompt-injection boundaries, and strict inline citation verification with automated abstention.

---

## Key Capabilities

- **Structural Document Chunking (`src/ingestion/chunker.py`):** Splits PDFs and raw text along contract/policy boundaries (`Article`, `Section X.Y`, Markdown headers) instead of blind character slicing, preserving exact `clause_ref` metadata for grounded citations.
- **Hybrid Retrieval with RRF (`src/retrieval/hybrid_store.py`):** Combines dense semantic vector search (`pgvector` cosine distance `<=>` with L2-normalized 768-dim embeddings) and sparse lexical search (Postgres GIN `tsvector` + `ts_rank_cd`) using Reciprocal Rank Fusion (`k=60`).
- **Strict Citation Enforcement & Abstention (`src/rag/auditor.py`):**
  - Every factual claim must include an exact `[doc_id | clause_ref]` citation.
  - Citations are programmatically validated against the retrieved chunk set; hallucinated references are flagged in `invalid_citations`.
  - Returns `abstained: true` (`ABSTAIN: Insufficient evidence...`) when context is insufficient rather than guessing.
- **Security Guardrails:** Retrieved chunks are wrapped inside `<untrusted_context>` XML boundaries with explicit instructions to ignore embedded prompt overrides. All API endpoints enforce Pydantic input validation (`min_length`, `max_length`, `top_k` bounds).
- **Automated Evaluation Gates (`evals/`):** Separates fast, zero-cost deterministic unit tests (`pytest -m "not integration"`) from live LLM integration gates (`pytest -m integration`) measured against `golden_dataset.json`.

---

## Architecture Overview

```text
PDF / Text Input
      │
      ▼
[Structural Chunker] ──► preserves doc_id + clause_ref metadata
      │
      ▼
[LiteLLM Embeddings] ──► gemini/gemini-embedding-001 (MRL truncated + L2-normalized to 768d)
      │
      ▼
[PostgreSQL 16 + pgvector]
   ├── Dense Vector Search (<=> cosine distance)
   └── Sparse Full-Text Search (GIN tsvector)
      │
      ▼
[RRF Fusion (k=60)] ──► Top-K grounded chunks
      │
      ▼
[RAG Auditor (gemini/gemini-3.5-flash-lite)]
   ├── <untrusted_context> prompt-injection boundary
   ├── Inline [doc_id | clause_ref] enforcement
   ├── Abstention gate
   └── Latency & token telemetry

   ## Evaluation Metrics (`gemini/gemini-3.5-flash-lite` + `gemini/gemini-embedding-001` MRL 768d)

Evaluated against `evals/golden_dataset.json` (answerable, unanswerable, and prompt-injection cases):

| Metric | Result | Target | Status |
| :--- | :---: | :---: | :---: |
| **Recall@5** | `1.00` | >= 0.90 | ✅ Passed |
| **Grounded Citation Accuracy** | `1.00` | >= 0.90 | ✅ Passed |
| **Abstention Rate (Unanswerable)** | `1.00` | 1.00 | ✅ Passed |
| **Avg Latency (ms)** | `547.7 ms` | < 2000 ms | ✅ Passed |
| **Avg Total Tokens / Query** | `485.5` | < 1000 | ✅ Passed |
```
