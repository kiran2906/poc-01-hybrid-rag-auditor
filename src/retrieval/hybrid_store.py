import os
import psycopg
from psycopg.rows import dict_row
from src.ingestion.chunker import StructuralChunk
import math

import litellm

litellm.drop_params = True

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL_NAME", "gemini/gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate dense embeddings via LiteLLM ( default to 768-dim Gemini)"""

    if not texts:
        return []
    response = litellm.embedding(
        model=EMBEDDING_MODEL,
        input=texts,
        api_key=os.getenv("GEMINI_API_KEY"),
        output_dimensionality=768,
    )
    return [_l2_normalize(item["embedding"][:EMBEDDING_DIM]) for item in response.data]


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@db:5432/postgres",
)


def _init_db(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id BIGSERIAL PRIMARY KEY,
                doc_id TEXT NOT NULL,
                clause_ref TEXT NOT NULL,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                embedding vector(3072) NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (
                    to_tsvector('english', clause_ref || ' ' || content)
                ) STORED
            );
            CREATE INDEX IF NOT EXISTS idx_rag_chunks_tsv ON rag_chunks USING GIN (tsv);
            """)
    conn.commit()


def upsert_chunks(chunks: list[StructuralChunk]) -> None:
    if not chunks:
        return
    embeddings = embed_texts([c.content for c in chunks])
    with psycopg.connect(DATABASE_URL) as conn:
        _init_db(conn)
        with conn.cursor() as cur:
            for chunk, vec in zip(chunks, embeddings):
                vec_str = "[" + ",".join(str(x) for x in vec) + "]"
                cur.execute(
                    """
                    INSERT INTO rag_chunks (doc_id, clause_ref, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    """,
                    (
                        chunk.doc_id,
                        chunk.clause_ref,
                        chunk.chunk_indx,
                        chunk.content,
                        vec_str,
                    ),
                )
        conn.commit()


def hybrid_search(query: str, top_k: int = 5, rrf_k: int = 60) -> list[dict]:
    query_vec = embed_texts([query])[0]
    vec_str = "[" + ",".join(str(x) for x in query_vec) + "]"

    sql = """
    WITH dense AS (
        SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS rank
        FROM rag_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT 20
    ),
    sparse AS (
        SELECT id, ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
        ) AS rank
        FROM rag_chunks
        WHERE tsv @@ plainto_tsquery('english', %s)
        LIMIT 20
    ),
    fused AS (
        SELECT
            COALESCE(dense.id, sparse.id) AS id,
            COALESCE(1.0 / (%s + dense.rank), 0.0) +
            COALESCE(1.0 / (%s + sparse.rank), 0.0) AS rrf_score
        FROM dense
        FULL OUTER JOIN sparse ON dense.id = sparse.id
    )
    SELECT c.doc_id, c.clause_ref, c.content, f.rrf_score
    FROM fused f
    JOIN rag_chunks c ON c.id = f.id
    ORDER BY f.rrf_score DESC
    LIMIT %s;
    """
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        _init_db(conn)
        with conn.cursor() as cur:
            cur.execute(sql, (vec_str, vec_str, query, query, rrf_k, rrf_k, top_k))
            return list(cur.fetchall())
