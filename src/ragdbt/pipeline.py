"""Orchestration : question → (réécriture) → recherche → réponse citée → journal."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunks import Chunk, build_chunks, load_chunks, save_chunks
from .lineage import Lineage
from .llm import Answer, LLMClient, answer, rewrite
from .parsing import load_project
from .retrieval import Retriever

DEFAULT_CORPUS = Path(os.environ.get("RAGDBT_CORPUS", "data/dbt_stripe"))
INDEX_PATH = Path(os.environ.get("RAGDBT_INDEX", "data/chunks.jsonl"))
ANSWER_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
REWRITE_MODEL = os.environ.get("CLAUDE_REWRITE_MODEL", "claude-haiku-5-5")


@dataclass
class Result:
    question: str
    search_query: str | None
    answer: Answer | None
    sources: list[dict]
    latency_ms: int


def build_index(corpus: Path = DEFAULT_CORPUS, out: Path = INDEX_PATH) -> list[Chunk]:
    chunks = build_chunks(load_project(corpus))
    save_chunks(chunks, out)
    return chunks


class RagPipeline:
    def __init__(self, chunks: list[Chunk], llm: LLMClient | None = None, embedder=None,
                 mode: str = "hybrid", k: int = 8, use_rewrite: bool = True, log_path: str | Path | None = None,
                 edges: set | None = None):
        self.retriever = Retriever(chunks, embedder)
        self.llm, self.mode, self.k, self.use_rewrite = llm, mode, k, use_rewrite
        self.log_path = Path(log_path) if log_path else None
        self.lineage = Lineage(edges) if edges is not None else None

    @classmethod
    def from_disk(cls, **kwargs) -> RagPipeline:
        if not INDEX_PATH.exists():
            build_index()
        return cls(load_chunks(INDEX_PATH), edges=load_project(DEFAULT_CORPUS).edges, **kwargs)

    def retrieve(self, question: str) -> tuple[list[tuple[Chunk, float]], str | None]:
        query = None
        if self.use_rewrite and self.llm is not None:
            query = rewrite(self.llm, question, REWRITE_MODEL)
        hits = self.retriever.search(question, k=self.k, mode=self.mode, extra_queries=[query] if query else None)
        return hits, query

    def ask(self, question: str) -> Result:
        t0 = time.perf_counter()
        hits, query = self.retrieve(question)
        chunks = [c for c, _ in hits]
        ans = answer(self.llm, question, chunks, ANSWER_MODEL) if self.llm is not None else None
        res = Result(question, query, ans,
                     [{"id": c.id, "kind": c.kind, "title": c.title, "path": c.path, "score": s, "text": c.text} for c, s in hits],
                     int((time.perf_counter() - t0) * 1000))
        self._log(res)
        return res

    def _log(self, res: Result) -> None:
        """Journal JSONL : question, requête réécrite, sources, citations, latence, tokens."""
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "question": res.question, "search_query": res.search_query,
                 "retrieved": [s["id"] for s in res.sources], "latency_ms": res.latency_ms,
                 "answer": asdict(res.answer) if res.answer else None}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
