"""Accès au modèle de langage (Claude) : réécriture de la question et réponse citée.

Le client est injectable : les tests utilisent un faux client, sans appel réseau ni clé.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol

from .chunks import Chunk

ABSTAIN = "Je ne trouve pas cette information dans la documentation fournie."

SYSTEM_ANSWER = f"""Tu es un assistant de documentation de données pour un projet dbt (package Fivetran Stripe).
Tu réponds en français, de façon précise et concise, UNIQUEMENT à partir des sources fournies.

Règles :
- Chaque affirmation est suivie de la ou des sources qui la justifient, au format [S1], [S2]…
- Garde les noms de modèles, de tables et de colonnes tels quels, entre accents graves (`stripe__balance_transactions`).
- Si les sources ne permettent pas de répondre, réponds exactement : « {ABSTAIN} » et rien d'autre.
- N'invente ni colonne, ni modèle, ni règle, ni valeur. Ne complète pas avec tes connaissances générales sur Stripe.
- Pour une question de lignage, appuie-toi sur les sources de type « lineage »."""

SYSTEM_REWRITE = """You turn a user question about a dbt project's documentation (Fivetran Stripe package) into ONE English
search query for a keyword and semantic search engine. Keep any model, table or column name exactly as written.
Add the likely English column or model terms (snake_case) if obvious. Return only the query, no explanation."""


class LLMClient(Protocol):
    def complete(self, system: str, user: str, max_tokens: int, model: str) -> tuple[str, dict]: ...


class AnthropicClient:
    def __init__(self, api_key: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete(self, system, user, max_tokens, model):
        msg = self.client.messages.create(model=model, max_tokens=max_tokens, system=system,
                                          messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return text.strip(), {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}


@dataclass
class Answer:
    text: str
    citations: list[str]                 # identifiants de chunks cités
    invalid_citations: list[str] = field(default_factory=list)
    abstained: bool = False
    grounded: bool = True                # au moins une citation valide, ou abstention
    usage: dict = field(default_factory=dict)


def format_sources(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[S{i}] ({c.kind} · {c.title} · {c.path})\n{c.text}" for i, c in enumerate(chunks, 1))


def parse_citations(text: str, chunks: list[Chunk]) -> tuple[list[str], list[str]]:
    """Associe les marqueurs [S#] aux chunks ; signale ceux qui ne correspondent à aucune source fournie."""
    cited, invalid = [], []
    for n in re.findall(r"\[S(\d+)\]", text):
        i = int(n)
        if 1 <= i <= len(chunks):
            if chunks[i - 1].id not in cited:
                cited.append(chunks[i - 1].id)
        elif f"S{n}" not in invalid:
            invalid.append(f"S{n}")
    return cited, invalid


def answer(client: LLMClient, question: str, chunks: list[Chunk], model: str, max_tokens: int = 600) -> Answer:
    user = f"Sources :\n\n{format_sources(chunks)}\n\nQuestion : {question}"
    text, usage = client.complete(SYSTEM_ANSWER, user, max_tokens, model)
    abstained = ABSTAIN.lower().rstrip(".") in text.lower()
    cited, invalid = parse_citations(text, chunks)
    return Answer(text, cited, invalid, abstained, grounded=abstained or (bool(cited) and not invalid), usage=usage)


def rewrite(client: LLMClient, question: str, model: str) -> str:
    text, _ = client.complete(SYSTEM_REWRITE, question, 80, model)
    return text.splitlines()[0].strip().strip('"') if text else question
