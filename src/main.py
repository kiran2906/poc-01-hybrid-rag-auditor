from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.ingestion.chunker import chunk_document, extract_text_from_pdf
from src.rag.auditor import audit_query
from src.retrieval.hybrid_store import (
    hybrid_search,
    upsert_chunks,
)  # adjust names to match your store

app = FastAPI(title="Hybrid Enterprise RAG Auditor", version="0.1.0")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class IngestTextRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=120)
    text: str = Field(..., min_length=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/ingest")
def ingest_text(payload: IngestTextRequest):
    chunks = chunk_document(doc_id=payload.doc_id, text=payload.text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No valid text chunks extracted.")
    upsert_chunks(chunks)
    return {"doc_id": payload.doc_id, "chunks_ingested": len(chunks)}


@app.post("/v1/ingest/pdf")
async def ingest_pdf(doc_id: str = Form(...), file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    pdf_bytes = await file.read()
    text = extract_text_from_pdf(pdf_bytes)
    chunks = chunk_document(doc_id=doc_id, text=text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in PDF.")
    upsert_chunks(chunks)
    return {"doc_id": doc_id, "chunks_ingested": len(chunks)}


@app.post("/v1/query")
def query_rag(payload: QueryRequest):
    chunks = hybrid_search(query=payload.query, top_k=payload.top_k)
    return audit_query(query=payload.query, chunks=chunks)
