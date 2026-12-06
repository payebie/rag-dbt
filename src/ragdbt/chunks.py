"""Découpage du projet dbt en chunks structurés.

Un chunk par modèle, par colonne, par table source et par lignage : le découpage suit la
structure de la documentation plutôt qu'une fenêtre de caractères, ce qui permet de citer
précisément « la colonne X du modèle Y ».
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .lineage import Lineage
from .parsing import DbtProject


@dataclass
class Chunk:
    id: str
    kind: str            # model | column | source_table | source_column | lineage
    title: str
    text: str
    path: str
    meta: dict = field(default_factory=dict)


def build_chunks(project: DbtProject) -> list[Chunk]:
    lineage = Lineage(project.edges)
    chunks: list[Chunk] = []

    for m in sorted(project.models.values(), key=lambda m: m.name):
        cols = ", ".join(c.name for c in m.columns)
        text = f"Model {m.name} (layer: {m.layer or 'unknown'})."
        if m.description:
            text += f" {m.description}"
        if m.tests:
            text += f" Model tests: {'; '.join(m.tests)}."
        if cols:
            text += f" Columns: {cols}."
        chunks.append(Chunk(f"model:{m.name}", "model", m.name, text, m.path or m.sql_path,
                            {"model": m.name, "layer": m.layer}))

        for c in m.columns:
            text = f"Column {c.name} of model {m.name}."
            if c.description:
                text += f" {c.description}"
            if c.tests:
                text += f" Tests: {', '.join(c.tests)}."
            chunks.append(Chunk(f"column:{m.name}.{c.name}", "column", f"{m.name}.{c.name}", text, m.path,
                                {"model": m.name, "column": c.name, "layer": m.layer}))

        chunks.append(Chunk(f"lineage:{m.name}", "lineage", f"Lignage de {m.name}", lineage.describe(m.name),
                            m.sql_path, {"model": m.name, "layer": m.layer}))

    for s in sorted(project.sources.values(), key=lambda s: s.fqn):
        text = f"Source table {s.fqn} (raw data loaded by Fivetran)."
        if s.description:
            text += f" {s.description}"
        used_by = lineage.downstream(f"source:{s.fqn}", depth=1)
        if used_by:
            text += f" Used by: {', '.join(used_by)}."
        chunks.append(Chunk(f"source:{s.fqn}", "source_table", s.fqn, text, s.path, {"source": s.fqn}))
        for c in s.columns:
            text = f"Column {c.name} of source table {s.fqn}."
            if c.description:
                text += f" {c.description}"
            chunks.append(Chunk(f"source_column:{s.fqn}.{c.name}", "source_column", f"{s.fqn}.{c.name}",
                                text, s.path, {"source": s.fqn, "column": c.name}))
    return chunks


def save_chunks(chunks: list[Chunk], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: str | Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
