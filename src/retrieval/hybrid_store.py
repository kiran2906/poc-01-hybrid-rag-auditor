import psycopg
from pgvector.psycopg import register_vector

import os
import litellm

litellm.drop_params = True

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini/text-embedding-004")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate text embeddings via LiteLLM (defaults to 768 - dim gemini)"""
    if not texts:
        return []
    response = litellm.embedding(
        model=EMBEDDING_MODEL,
        input=texts,
        api_key=os.getenv("GEMINI_API_KEY")
    )
    
    return [item["embedding"] for item in response.data]


INIT_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL,
    clause_ref TEXT NOT NULL,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    embedding vector(768),
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', clause_ref || ' ' || content)) STORED  
);

CREATE INDEX IF NOT EXISTS idx_chunks_fts ON document_chunks USING GIN (fts);
"""


class HybridStore:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def init_schema(self) -> None:
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute(INIT_SQL)

    def upsert_chunk(
        self, doc_id: str, clause_ref: str, content: str, embedding: list[float]
    ) -> None:
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            register_vector(conn)
            conn.execute(
                """
                INSERT INTO document_chunks (doc_id, clause_ref, content, embedding)
                VALUES (%s, %s, %s, %s)
                """,
                (doc_id, clause_ref, content, embedding),
            )

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[dict]:
        """Combines dense cosine distance and sparse BM25-style ts_rank via Reciprocal Rank Fusion."""
        sql = """
        WITH semantic AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS rank
            FROM document_chunks
            LIMIT 20
        ),
        keyword AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(fts, plainto_tsquery('english', %s)) DESC) AS rank
            FROM document_chunks
            WHERE fts @@ plainto_tsquery('english', %s)
            LIMIT 20
        )
        SELECT
            d.doc_id,
            d.clause_ref,
            d.content,
            COALESCE(1.0 / (%s + s.rank), 0.0) + COALESCE(1.0 / (%s + k.rank), 0.0) AS rrf_score
        FROM document_chunks d
        LEFT JOIN semantic s ON d.id = s.id
        LEFT JOIN keyword k ON d.id = k.id
        WHERE s.id IS NOT NULL OR k.id IS NOT NULL
        ORDER BY rrf_score DESC
        LIMIT %s;
        """
        with psycopg.connect(self.dsn) as conn:
            register_vector(conn)
            rows = conn.execute(
                sql, (query_embedding, query_text, query_text, rrf_k, rrf_k, top_k)
            ).fetchall()

        return [
            {
                "doc_id": r[0],
                "clause_ref": r[1],
                "content": r[2],
                "rrf_score": round(float(r[3]), 4),
            }
            for r in rows
        ]
