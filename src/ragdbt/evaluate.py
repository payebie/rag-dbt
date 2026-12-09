"""Évaluation : qualité de la recherche (Hit@k, MRR) et de la réponse (abstention, citations, exactitude).

La recherche s'évalue sans clé API. La génération et la réécriture de requête nécessitent Claude.
"""
from __future__ import annotations

import fnmatch
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from .chunks import Chunk
from .llm import LLMClient
from .retrieval import Retriever

JUDGE_SYSTEM = """Tu évalues la réponse d'un assistant de documentation. Compare-la à la réponse de référence.
Réponds uniquement par un objet JSON sur une seule ligne, sans bloc de code ni texte autour :
{"correct": true|false, "raison": "<une phrase courte>"}.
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


def parse_verdict(text: str) -> tuple[bool | None, str]:
    """Lit le verdict du juge. Tolère un JSON tronqué ou entouré de texte ; None si aucun verdict lisible."""
    text = (text or "").strip()
    if "{" in text and "}" in text:
        try:
            data = json.loads(text[text.index("{"): text.rindex("}") + 1])
            return bool(data.get("correct")), str(data.get("raison", ""))
        except ValueError:
            pass
    m = re.search(r'"correct"\s*:\s*(true|false)', text)
    if m:
        reason = re.search(r'"raison"\s*:\s*"([^"]*)', text)
        return m.group(1) == "true", reason.group(1) if reason else ""
    return None, f"verdict illisible : {text[:80]!r}"


def judge(client: LLMClient, model: str, question: str, reference: str, answer_text: str) -> tuple[bool | None, str]:
    user = f"Question : {question}\nRéférence : {reference}\nRéponse évaluée : {answer_text}"
    text, _ = client.complete(JUDGE_SYSTEM, user, 1024, model)
    return parse_verdict(text)


def summarize(rows: list[dict]) -> dict:
    """Métriques de génération. Un verdict illisible n'est compté ni juste ni faux : il est signalé à part."""
    ans = [r for r in rows if r["answerable"]]
    out = [r for r in rows if not r["answerable"]]
    given = [r for r in ans if not r["abstained"]]
    judged = [r for r in given if r["correct"] is not None]
    correct = sum(bool(r["correct"]) for r in judged)
    return {
        "n": len(rows),
        "answered_when_answerable": round(len(given) / len(ans), 3),
        "abstained_when_unanswerable": round(sum(r["abstained"] for r in out) / len(out), 3) if out else None,
        "grounded_rate": round(sum(r["grounded"] for r in rows) / len(rows), 3),
        "cites_gold_source": round(sum(bool(r["cites_gold"]) for r in ans) / len(ans), 3),
        "judge_correct": round(correct / len(judged), 3) if judged else None,
        "correct_over_answerable": round(correct / len(ans), 3) if judged else None,
        "judge_unreadable": len(given) - len(judged),
        "median_latency_ms": sorted(r["latency_ms"] for r in rows)[len(rows) // 2],
    }


def rejudge(path: str | Path, questions: list[Question], client: LLMClient, model: str) -> dict:
    """Relance uniquement le juge sur des réponses déjà enregistrées (sans régénérer les réponses)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    refs = {q.id: q for q in questions}
    for r in data["rows"]:
        if r["answerable"] and not r["abstained"]:
            q = refs[r["id"]]
            r["correct"], r["judge_reason"] = judge(client, model, q.question_fr, q.reference, r["answer"])
    data = {**summarize(data["rows"]), "rows": data["rows"]}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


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
    return {**summarize(rows), "rows": rows}
