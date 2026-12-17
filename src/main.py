import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
import litellm

litellm.drop_params = True  # Automatically strips unsupported params per provider / model


class Settings(BaseSettings):
    model_name: str = "gemini/gemini-3.5-flash-lite"  # Swap to "ollama/llama3.2" for 100% offline
    gemini_api_key: str = ""
    database_url: str = "postgresql://poc_user:poc_password@db:5432/poc_db"

    class Config:
        env_file = ".env"


settings = Settings()
app = FastAPI(title="AI Architect POC Template", version="0.1.0")


class QueryRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    system_prompt: str = "You are a precise enterprise AI assistant. Cite sources or state uncertainty."


class QueryResponse(BaseModel):
    answer: str
    model: str
    latency_ms: float
    total_tokens: int


@app.get("/health")
def health_check():
    return {"status": "ok", "model": settings.model_name}


@app.post("/v1/query", response_model=QueryResponse)
async def run_query(req: QueryRequest):
    start = time.perf_counter()
    try:
        response = await litellm.acompletion(
            model=settings.model_name,
            api_key=settings.gemini_api_key or None,
            messages=[
                {"role": "system", "content": req.system_prompt},
                {"role": "user", "content": req.prompt},
            ],
            #temperature=0.1,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        usage = response.usage
        return QueryResponse(
            answer=response.choices[0].message.content,
            model=settings.model_name,
            latency_ms=latency_ms,
            total_tokens=getattr(usage, "total_tokens", 0),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM gateway error: {str(exc)}")