"""Ligne de commande : python -m ragdbt <commande>.

  fetch            télécharge le corpus (fivetran/dbt_stripe, commit figé)
  index            construit les chunks (data/chunks.jsonl)
  ask "question"   pose une question (nécessite ANTHROPIC_API_KEY)
  lineage MODEL    affiche le lignage amont / aval calculé à partir du graphe
  eval-retrieval   mesure la recherche (sans clé ; --dense et --rewrite pour les variantes avancées)
  eval-generation  mesure les réponses de bout en bout (nécessite ANTHROPIC_API_KEY)
  rejudge          relance seulement le juge sur les réponses enregistrées
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import pipeline as P
from .chunks import load_chunks
from .evaluate import check_gold, generation_metrics, load_questions, rejudge, retrieval_metrics
from .lineage import Lineage
from .parsing import load_project
from .retrieval import Retriever

CORPUS_REPO = "https://github.com/fivetran/dbt_stripe.git"
CORPUS_COMMIT = "348c8954b5517995e3e0a90e21b7ab2fc59d3bf2"
RESULTS = Path("eval/results")


def cmd_fetch(_):
    dest = P.DEFAULT_CORPUS
    if not dest.exists():
        subprocess.run(["git", "clone", "--quiet", CORPUS_REPO, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", CORPUS_COMMIT], check=True)
    print(f"Corpus prêt : {dest} @ {CORPUS_COMMIT[:8]}")


def cmd_index(_):
    chunks = P.build_index()
    kinds: dict[str, int] = {}
    for c in chunks:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    print(f"{len(chunks)} chunks écrits dans {P.INDEX_PATH} : {kinds}")


def _embedder(enabled: bool):
    if not enabled:
        return None
    from .retrieval import E5Embedder
    return E5Embedder()


def _llm():
    """Vérifie la clé avant tout traitement long (calcul des embeddings, évaluation)."""
    import os
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY n'est pas définie dans ce terminal.\n"
                 "PowerShell : $env:ANTHROPIC_API_KEY = \"sk-ant-...\"    Bash : export ANTHROPIC_API_KEY=sk-ant-...")
    from .llm import AnthropicClient
    return AnthropicClient()


def cmd_ask(a):
    llm = _llm()
    pipe = P.RagPipeline.from_disk(llm=llm, embedder=_embedder(a.dense), mode="hybrid" if a.dense else "bm25",
                                   k=a.k, log_path="logs/queries.jsonl")
    res = pipe.ask(a.question)
    print(res.answer.text, "\n")
    if res.search_query:
        print(f"Requête de recherche : {res.search_query}")
    for i, s in enumerate(res.sources, 1):
        mark = "*" if s["id"] in res.answer.citations else " "
        print(f"{mark}[S{i}] {s['id']}  ({s['path']})")
    if not res.answer.grounded:
        print("\nAttention : réponse sans citation valide.", file=sys.stderr)


def cmd_lineage(a):
    lin = Lineage(load_project(P.DEFAULT_CORPUS).edges)
    print(f"Amont de {a.model} :")
    for n in lin.upstream(a.model, a.depth):
        print("  ", n)
    print(f"Aval de {a.model} :")
    for n in lin.downstream(a.model, a.depth):
        print("  ", n)


def _table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n" for r in rows)


def cmd_eval_retrieval(a):
    chunks = load_chunks(P.INDEX_PATH) if P.INDEX_PATH.exists() else P.build_index()
    questions = load_questions(a.questions)
    errors = check_gold(questions, chunks)
    if errors:
        sys.exit("Annotations sans chunk correspondant :\n" + "\n".join(errors))
    llm = _llm() if a.rewrite else None      # échoue tout de suite si la clé manque
    emb = _embedder(a.dense)
    retriever = Retriever(chunks, emb)
    configs = [("BM25, question en anglais", "en", "bm25", False, False, False),
               ("BM25, question en français", "fr", "bm25", False, False, False),
               ("+ liaison d'identifiants", "fr", "bm25", True, False, False),
               ("+ glossaire FR→EN", "fr", "bm25", True, True, False)]
    if emb:
        configs += [("Embeddings e5 seuls", "fr", "dense", False, False, False),
                    ("Hybride BM25 + e5 + identifiants + glossaire", "fr", "hybrid", True, True, False)]
    rewrites = None
    if a.rewrite:
        cache = RESULTS / "rewrites.json"
        rewrites = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        from .llm import rewrite
        for q in questions:
            if q.answerable and q.id not in rewrites:
                rewrites[q.id] = rewrite(llm, q.question_fr, P.REWRITE_MODEL)
        RESULTS.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rewrites, ensure_ascii=False, indent=1), encoding="utf-8")
        configs.append(("+ réécriture Claude", "fr", "hybrid" if emb else "bm25", True, True, True))
    rows, full = [], {}
    for name, lang, mode, ent, glo, rw in configs:
        m = retrieval_metrics(retriever, questions, lang=lang, mode=mode, entities=ent, glossary=glo,
                              rewrites=rewrites if rw else None)
        full[name] = m
        rows.append({"Configuration": name, "Hit@1": m["hit@1"], "Hit@3": m["hit@3"], "Hit@5": m["hit@5"], "MRR@10": m["mrr@10"]})
    tag = Path(a.questions).stem
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"retrieval-{tag}.json").write_text(json.dumps(full, ensure_ascii=False, indent=1), encoding="utf-8")
    md = _table(rows, ["Configuration", "Hit@1", "Hit@3", "Hit@5", "MRR@10"])
    (RESULTS / f"retrieval-{tag}.md").write_text(md, encoding="utf-8")
    print(f"{sum(q.answerable for q in questions)} questions avec réponse ({a.questions})\n")
    print(md)


def cmd_eval_generation(a):
    llm = _llm()
    emb = _embedder(a.dense)
    pipe = P.RagPipeline.from_disk(llm=llm, embedder=emb, mode="hybrid" if emb else "bm25", k=a.k,
                                   use_rewrite=not a.no_rewrite, log_path="logs/eval.jsonl")
    m = generation_metrics(pipe, load_questions(a.questions), judge_client=llm, judge_model=P.ANSWER_MODEL)
    tag = Path(a.questions).stem
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"generation-{tag}.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {k: v for k, v in m.items() if k != "rows"}
    (RESULTS / f"generation-{tag}.md").write_text(_table([summary], list(summary)), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def cmd_rejudge(a):
    llm = _llm()
    tag = Path(a.questions).stem
    path = RESULTS / f"generation-{tag}.json"
    m = rejudge(path, load_questions(a.questions), llm, P.ANSWER_MODEL)
    summary = {k: v for k, v in m.items() if k != "rows"}
    (RESULTS / f"generation-{tag}.md").write_text(_table([summary], list(summary)), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main(argv=None):
    # Console Windows en cp1252 : forcer l'UTF-8 pour les accents et les flèches des tableaux
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="ragdbt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").set_defaults(fn=cmd_fetch)
    sub.add_parser("index").set_defaults(fn=cmd_index)
    p = sub.add_parser("ask"); p.add_argument("question"); p.add_argument("-k", type=int, default=8)
    p.add_argument("--dense", action="store_true", help="active les embeddings e5 (recherche hybride)"); p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("lineage"); p.add_argument("model"); p.add_argument("--depth", type=int, default=None); p.set_defaults(fn=cmd_lineage)
    p = sub.add_parser("eval-retrieval"); p.add_argument("--questions", default="eval/questions.yaml")
    p.add_argument("--dense", action="store_true"); p.add_argument("--rewrite", action="store_true"); p.set_defaults(fn=cmd_eval_retrieval)
    p = sub.add_parser("eval-generation"); p.add_argument("--questions", default="eval/questions.yaml")
    p.add_argument("-k", type=int, default=8); p.add_argument("--dense", action="store_true")
    p.add_argument("--no-rewrite", action="store_true"); p.set_defaults(fn=cmd_eval_generation)
    p = sub.add_parser("rejudge", help="relance le juge sur les réponses déjà enregistrées")
    p.add_argument("--questions", default="eval/questions.yaml"); p.set_defaults(fn=cmd_rejudge)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
