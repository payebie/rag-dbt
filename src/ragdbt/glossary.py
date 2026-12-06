"""Glossaire métier français → anglais pour l'expansion de requête, sans appel à un LLM.

Vocabulaire générique de la facturation et des paiements (pas spécifique au jeu d'évaluation) :
il comble l'écart entre une question en français et une documentation en anglais.
"""
from __future__ import annotations

import re
import unicodedata

GLOSSARY = {
    "abonnement": "subscription", "abonnements": "subscription", "article": "item", "articles": "item",
    "client": "customer", "clients": "customer", "compte": "account", "comptes": "account",
    "facture": "invoice", "factures": "invoice", "facturation": "invoice billing", "ligne": "record row line",
    "lignes": "record row line", "remboursement": "refund", "remboursements": "refund", "rembourse": "refunded",
    "frais": "fee", "commission": "fee", "solde": "balance", "soldes": "balance", "versement": "payout",
    "versements": "payout", "litige": "dispute", "litiges": "dispute", "paiement": "charge payment",
    "paiements": "charge payment", "montant": "amount", "montants": "amount", "devise": "currency",
    "unite": "unit currency", "monetaire": "currency", "statut": "status", "statuts": "status",
    "quotidien": "daily", "journalier": "daily", "mensuel": "monthly", "mois": "month", "jour": "day",
    "remise": "discount", "remises": "discount", "raison": "reason", "raisons": "reason",
    "granularite": "grain each record represents", "represente": "represents each record",
    "unicite": "unique combination", "unique": "unique", "test": "test", "teste": "test",
    "depend": "built from lineage", "dependances": "lineage built from", "utilisent": "used by lineage",
    "utilise": "used by", "impactes": "used by downstream", "alimentent": "upstream sources lineage",
    "source": "source", "sources": "source", "brute": "raw", "brutes": "raw", "table": "table",
    "contient": "contains", "disponible": "available", "disponibles": "available", "fonds": "funds",
    "date": "date", "arrivee": "arrival", "prevue": "expected", "automatique": "automatic",
    "annule": "canceled", "annulation": "cancel", "periode": "period", "fin": "end", "debut": "start",
    "rapprochement": "reconciliation", "rapport": "report", "variation": "movement change",
    "partiellement": "partially", "net": "net", "brut": "gross", "taux": "rate", "proprietaire": "owner",
    "calendrier": "calendar date spine", "categorie": "category", "categories": "category",
}


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def expand(question: str) -> str:
    """Retourne les équivalents anglais des mots du glossaire présents dans la question."""
    words = re.findall(r"[a-z0-9_]+", _fold(question))
    return " ".join(dict.fromkeys(GLOSSARY[w] for w in words if w in GLOSSARY))
