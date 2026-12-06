"""Recherche : BM25 (lexical), embeddings (sémantique, optionnel), liaison d'entités, fusion RRF.

Le corpus fait environ 1 500 chunks : un index en mémoire suffit. Une base vectorielle
(pgvector, FAISS) n'apporterait rien à cette échelle et ajouterait une dépendance.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunks import Chunk
from .glossary import expand

STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "does", "do", "can", "le", "la", "les", "de", "des", "du", "un",
    "une", "et", "est", "en", "que", "qui", "quoi", "quel", "quelle", "quels", "quelles", "dans", "pour",
    "par", "sur", "au", "aux", "ce", "cette", "ces", "il", "elle", "ne", "pas", "plus", "ou", "où",
    "comment", "combien", "est-ce", "d", "l"}


def tokenize(text: str) -> list[str]:
    """Minuscules, découpage sur la ponctuation ; les identifiants snake_case sont gardés entiers ET découpés."""
    tokens: list[str] = []
    for tok in re.findall(r"[a-z0-9_]+", text.lower()):
        parts = [p for p in tok.split("_") if p]
        for t in ([tok] if len(parts) > 1 else []) + parts:
            if t in STOP or len(t) < 2:
                continue
            if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
                t = t[:-1]          # racinisation minimale : transactions -> transaction
            tokens.append(t)
    return tokens


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if f:
                    norm = f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
                    out[i] += idf * norm
        return out


class Embedder(Protocol):
    name: str
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...
    def encode_passages(self, texts: list[str]) -> np.ndarray: ...


class E5Embedder:
    """Embeddings multilingues (intfloat/multilingual-e5-*) : une question en français retrouve une doc en anglais."""

    def __init__(self, model: str = "intfloat/multilingual-e5-base"):
        from sentence_transformers import SentenceTransformer  # dépendance optionnelle
        self.name = model
        self.model = SentenceTransformer(model)

    def encode_queries(self, texts):
        return self.model.encode([f"query: {t}" for t in texts], normalize_embeddings=True)

    def encode_passages(self, texts):
        return self.model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True,
                                 batch_size=64, show_progress_bar=True)


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion : combine des classements sans avoir à normaliser leurs scores."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=lambda i: -score[i])


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, cache_dir: str | Path = ".cache"):
        self.chunks = chunks
        self.bm25 = BM25([tokenize(f"{c.title} {c.text}") for c in chunks])
        self.embedder = embedder
        self.vectors = self._embed_corpus(Path(cache_dir)) if embedder else None
        # Entités connues : noms de modèles, de tables sources et de colonnes
        self.models = {c.meta["model"] for c in chunks if c.kind == "model"}
        self.by_id = {c.id: i for i, c in enumerate(chunks)}
        self.sources = {c.meta["source"] for c in chunks if c.kind == "source_table"}
        self.columns_by_name: dict[str, list[str]] = {}
        self.columns_by_model: dict[str, list[str]] = {}
        for c in chunks:
            if c.kind == "column":
                self.columns_by_name.setdefault(c.meta["column"], []).append(c.id)
                self.columns_by_model.setdefault(c.meta["model"], []).append(c.meta["column"])

    def _embed_corpus(self, cache_dir: Path) -> np.ndarray:
        digest = hashlib.sha1("".join(c.id + c.text for c in self.chunks).encode()).hexdigest()[:12]
        path = cache_dir / f"emb-{self.embedder.name.replace('/', '_')}-{digest}.npy"
        if path.exists():
            return np.load(path)
        vec = np.asarray(self.embedder.encode_passages([f"{c.title}. {c.text}" for c in self.chunks]))
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vec)
        return vec

    def bm25_rank(self, query: str, n: int = 50) -> list[int]:
        s = self.bm25.scores(tokenize(query))
        idx = np.argsort(-s)[:n]
        return [int(i) for i in idx if s[i] > 0]

    def dense_rank(self, query: str, n: int = 50) -> list[int]:
        q = np.asarray(self.embedder.encode_queries([query]))[0]
        s = self.vectors @ q
        return [int(i) for i in np.argsort(-s)[:n]]

    def entity_rank(self, query: str) -> list[int]:
        """Liaison d'entités : un identifiant cité tel quel (modèle, table source, colonne) fait remonter son chunk.

        Calcul déterministe : c'est le code qui reconnaît les noms, pas le modèle de langage.
        """
        q = query.lower()
        ids: list[str] = []
        models = [m for m in self.models if re.search(rf"\b{re.escape(m)}\b", q)]
        idents = set(re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)+", q))   # identifiants snake_case
        for m in sorted(models, key=len, reverse=True):
            # colonnes du modèle cité, y compris les noms d'un seul mot (status, revenue)
            cols = [c for c in self.columns_by_model.get(m, []) if re.search(rf"\b{re.escape(c)}\b", q.replace(m, " "))]
            ids += [f"model:{m}", f"lineage:{m}"] + [f"column:{m}.{c}" for c in cols]
        for c in sorted(idents - set(models)):
            ids += self.columns_by_name.get(c, [])
        for src in self.sources:
            name = src.split(".", 1)[1]
            if re.search(rf"\b{re.escape(src)}\b", q) or ("source" in q and re.search(rf"\b{re.escape(name)}\b", q)):
                ids.append(f"source:{src}")
        return [self.by_id[i] for i in dict.fromkeys(ids) if i in self.by_id]

    def search(self, query: str, k: int = 8, mode: str = "hybrid", extra_queries: list[str] | None = None,
               entities: bool = True, glossary: bool = True) -> list[tuple[Chunk, float]]:
        """mode : bm25 | dense | hybrid.
        extra_queries : reformulations (ex. réécriture anglaise par Claude).
        entities : liaison d'identifiants ; glossary : expansion français → anglais."""
        if glossary:
            exp = expand(query)
            extra_queries = (extra_queries or []) + ([f"{query} {exp}"] if exp else [])
        queries = [query] + (extra_queries or [])
        rankings: list[list[int]] = []
        for q in queries:
            if mode in ("bm25", "hybrid"):
                rankings.append(self.bm25_rank(q))
            if mode in ("dense", "hybrid") and self.vectors is not None:
                rankings.append(self.dense_rank(q))
            ent = self.entity_rank(q) if entities else []
            if ent:
                rankings.append(ent)
        fused = rrf(rankings)
        total = sum(1.0 / (60 + r + 1) for r in range(len(rankings))) or 1.0
        out = []
        for i in fused[:k]:
            score = sum(1.0 / (60 + rk.index(i) + 1) for rk in rankings if i in rk) / total
            out.append((self.chunks[i], round(score, 4)))
        return out
