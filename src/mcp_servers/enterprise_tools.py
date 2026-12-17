import os
from mcp.server.fastmcp import FastMCP
from pydantic import Field
import litellm
from src.retrieval.hybrid_store import HybridStore

mcp = FastMCP("EnterpriseKnowledgeServer")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://poc_user:poc_password@db:5432/poc_db")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")


async def embed_text(text: str) -> list[float]:
    res = await litellm.aembedding(
        model="gemini/text-embedding-004",
        api_key=GEMINI_API_KEY or None,
        input=[text],
    )
    return res.data[0]["embedding"]


@mcp.tool()
async def search_contract_clauses(
    query: str = Field(..., description="Natural language question or exact clause ID (e.g. 'Section 14.2')"),
    top_k: int = Field(default=3, ge=1, le=10, description="Number of ranked clauses to return"),
) -> list[dict]:
    """Retrieve enterprise contract clauses using hybrid vector + keyword Reciprocal Rank Fusion."""
    store = HybridStore(DATABASE_URL)
    q_vec = await embed_text(query)
    return store.hybrid_search(query_text=query, query_embedding=q_vec, top_k=top_k)


if __name__ == "__main__":
    mcp.run()