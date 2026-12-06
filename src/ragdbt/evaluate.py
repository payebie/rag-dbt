"""Évaluation : qualité de la recherche (Hit@k, MRR) et de la réponse (abstention, citations, exactitude).

La recherche s'évalue sans clé API. La génération et la réécriture de requête nécessitent Claude.
"""
from __future__ import annotations

import fnmatch
import json
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from .chunks import Chunk
from .llm import LLMClient
from .retrieval import Retriever

JUDGE_SYSTEM = """Tu évalues la réponse d'un assistant de documentation. Compare-la à la réponse de référence.
Réponds uniquement par un JSON : {"correct": true|false, "raison": "<une phrase>"}.
"correct" est true si la réponse contient l'information essentielle de la référence, sans la contredire ni ajouter
d'affirmation fausse. Une formulation différente ou plus détaillée reste correcte."""


@dataclass
class Question:
    id: str
    category: str
    question_fr: str
    question_en: str
    relevant: list[str]
    reference: str = ""
    answerable: bool = True


def load_questions(path: str | Path = "eval/questions.yaml") -> list[Question]:
    return [Question(**q) for q in yaml.safe_load(Path(path).read_text(encoding="utf-8"))]


def is_relevant(chunk_id: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(chunk_id, p) for p in patterns)


def check_gold(questions: list[Question], chunks: list[Chunk]) -> list[str]:
    """Signale les motifs de référence qui ne correspondent à aucun chunk (erreur d'annotation)."""
    ids = [c.id for c in chunks]
    return [f"{q.id}: {p}" for q in questions for p in q.relevant if not any(fnmatch.fnmatchcase(i, p) for i in ids)]


def retrieval_metrics(retriever: Retriever, questions: list[Question], lang: str = "fr", mode: str = "bm25",
                      ks=(1, 3, 5, 8), rewrites: dict[str, str] | None = None,
                      entities: bool = True, glossary: bool = True) -> dict:
    per_q, mrr = [], 0.0
    answerable = [q for q in questions if q.answerable]
    hits = {k: 0 for k in ks}
    for q in answerable:
        text = q.question_fr if lang == "fr" else q.question_en
        extra = [rewrites[q.id]] if rewrites and q.id in rewrites else None
        ranked = [c.id for c, _ in retriever.search(text, k=10, mode=mode, extra_queries=extra,
                                                     entities=entities, glossary=glossary)]
        rank = next((i + 1 for i, cid in enumerate(ranked) if is_relevant(cid, q.relevant)), None)
        for k in ks:
            hits[k] += int(rank is not None and rank <= k)
        mrr += 1.0 / rank if rank else 0.0
        per_q.append({"id": q.id, "category": q.category, "rank": rank, "top3": ranked[:3]})
    n = len(answerable)
    by_cat: dict[str, list[int]] = {}
    for r in per_q:
        by_cat.setdefault(r["category"], []).append(int(r["rank"] is not None and r["rank"] <= 5))
    return {"n": n, **{f"hit@{k}": round(hits[k] / n, 3) for k in ks}, "mrr@10": round(mrr / n, 3),
            "hit@5_by_category": {c: round(sum(v) / len(v), 3) for c, v in by_cat.items()}, "per_question": per_q}


def judge(client: LLMClient, model: str, question: str, reference: str, answer_text: str) -> tuple[bool, str]:
    user = f"Question : {question}\nRéférence : {reference}\nRéponse évaluée : {answer_text}"
    text, _ = client.complete(JUDGE_SYSTEM, user, 150, model)
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
        return bool(data.get("correct")), str(data.get("raison", ""))
    except ValueError:
        return False, f"réponse du juge illisible : {text[:80]}"


def generation_metrics(pipeline, questions: list[Question], judge_client: LLMClient | None = None,
                       judge_model: str = "claude-sonnet-5-5") -> dict:
    """Pose chaque question en français au pipeline complet et mesure abstention, citations et exactitude."""
    rows = []
    for q in questions:
        res = pipeline.ask(q.question_fr)
        a = res.answer
        cites_gold = any(is_relevant(c, q.relevant) for c in a.citations) if q.answerable else None
        correct, reason = (None, "")
        if judge_client and q.answerable and not a.abstained:
            correct, reason = judge(judge_client, judge_model, q.question_fr, q.reference, a.text)
        rows.append({"id": q.id, "category": q.category, "answerable": q.answerable, "abstained": a.abstained,
                     "grounded": a.grounded, "invalid_citations": a.invalid_citations, "cites_gold": cites_gold,
                     "correct": correct, "judge_reason": reason, "answer": a.text, "latency_ms": res.latency_ms,
                     "usage": a.usage})
        time.sleep(0.2)
    ans = [r for r in rows if r["answerable"]]
    out = [r for r in rows if not r["answerable"]]
    judged = [r for r in ans if r["correct"] is not None]
    return {
        "n": len(rows),
        "answered_when_answerable": round(sum(not r["abstained"] for r in ans) / len(ans), 3),
        "abstained_when_unanswerable": round(sum(r["abstained"] for r in out) / len(out), 3) if out else None,
        "grounded_rate": round(sum(r["grounded"] for r in rows) / len(rows), 3),
        "cites_gold_source": round(sum(bool(r["cites_gold"]) for r in ans) / len(ans), 3),
        "judge_correct": round(sum(r["correct"] for r in judged) / len(judged), 3) if judged else None,
        "median_latency_ms": sorted(r["latency_ms"] for r in rows)[len(rows) // 2],
        "rows": rows,
    }
