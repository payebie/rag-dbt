"""API HTTP : uvicorn ragdbt.api:app --reload (nécessite ANTHROPIC_API_KEY)."""
from __future__ import annotations

import os
from dataclasses import asdict
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .lineage import Lineage
from .llm import AnthropicClient
from .parsing import load_project
from .pipeline import DEFAULT_CORPUS, RagPipeline

app = FastAPI(title="RAG documentation dbt Stripe", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    embedder = None
    if os.environ.get("RAGDBT_DENSE") == "1":
        from .retrieval import E5Embedder
        embedder = E5Embedder()
    return RagPipeline.from_disk(llm=AnthropicClient(), embedder=embedder,
                                 mode="hybrid" if embedder else "bm25", log_path="logs/api.jsonl")


@lru_cache(maxsize=1)
def get_lineage() -> Lineage:
    return Lineage(load_project(DEFAULT_CORPUS).edges)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    res = get_pipeline().ask(req.question)
    return {"question": res.question, "search_query": res.search_query, "answer": asdict(res.answer),
            "sources": [{k: v for k, v in s.items() if k != "text"} for s in res.sources], "latency_ms": res.latency_ms}


@app.get("/lineage/{model}")
def lineage(model: str, depth: int | None = None):
    lin = get_lineage()
    if model not in lin.parents and model not in lin.children:
        raise HTTPException(404, f"Modèle inconnu : {model}")
    return {"model": model, "upstream": lin.upstream(model, depth), "downstream": lin.downstream(model, depth)}
