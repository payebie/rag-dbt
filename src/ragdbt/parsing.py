"""Lecture d'un projet dbt : modèles, colonnes, tests, sources, blocs de documentation et lignage.

On lit directement les fichiers YAML, Markdown et SQL du dépôt, sans exécuter dbt :
le corpus reste reproductible et le parsing testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DOC_BLOCK = re.compile(r"\{%-?\s*docs\s+(\w+)\s*-?%\}(.*?)\{%-?\s*enddocs\s*-?%\}", re.DOTALL)
DOC_CALL = re.compile(r"""["']?\{\{\s*doc\(\s*['"](\w+)['"]\s*\)\s*\}\}["']?""")
REF_CALL = re.compile(r"""\bref\(\s*['"]([\w.]+)['"]\s*\)""")
SOURCE_CALL = re.compile(r"""\bsource\(\s*['"](\w+)['"]\s*,\s*['"](\w+)['"]\s*\)""")
TABLE_IDENTIFIER = re.compile(r"""table_identifier\s*=\s*['"](\w+)['"]""")
TABLE_IDENTIFIER_VAR = re.compile(r"""table_identifier\s*=\s*(\w+)""")
JINJA_SET = re.compile(r"""\{%-?\s*set\s+(\w+)\s*=(.*?)-?%\}""", re.DOTALL)


@dataclass
class Column:
    name: str
    description: str = ""
    tests: list[str] = field(default_factory=list)


@dataclass
class Model:
    name: str
    path: str                     # fichier YAML qui documente le modèle
    sql_path: str = ""            # fichier SQL du modèle
    layer: str = ""
    description: str = ""
    tests: list[str] = field(default_factory=list)
    columns: list[Column] = field(default_factory=list)


@dataclass
class SourceTable:
    source: str
    name: str
    path: str
    description: str = ""
    columns: list[Column] = field(default_factory=list)

    @property
    def fqn(self) -> str:
        return f"{self.source}.{self.name}"


@dataclass
class DbtProject:
    root: Path
    name: str
    models: dict[str, Model]
    sources: dict[str, SourceTable]
    edges: set[tuple[str, str]]   # (amont, aval), noms de modèles ou "source:schema.table"
    docs: dict[str, str]


def _clean(text: str | None, docs: dict[str, str]) -> str:
    """Remplace les appels {{ doc('x') }} par le texte du bloc et normalise les espaces."""
    if not text:
        return ""
    text = DOC_CALL.sub(lambda m: " " + docs.get(m.group(1), "") + " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


def _render_test(test) -> str:
    """Rend un test dbt lisible : not_null, unique, accepted_values, unicité composite…"""
    if isinstance(test, str):
        return test
    if isinstance(test, dict) and test:
        name, conf = next(iter(test.items()))
        conf = conf or {}
        args = conf.get("arguments", conf) if isinstance(conf, dict) else {}
        short = name.split(".")[-1]
        if "combination_of_columns" in args:
            return f"{short}({', '.join(args['combination_of_columns'])})"
        if "values" in args:
            return f"{short}({', '.join(map(str, args['values']))})"
        if "to" in args:
            return f"{short}(to {args['to']}, field {args.get('field', '?')})"
        return short
    return str(test)


def _tests(node: dict) -> list[str]:
    raw = (node.get("data_tests") or []) + (node.get("tests") or [])
    return [_render_test(t) for t in raw]


def _columns(node: dict, docs: dict[str, str]) -> list[Column]:
    return [Column(c["name"], _clean(c.get("description"), docs), _tests(c))
            for c in node.get("columns") or [] if c.get("name")]


def _is_tmp(sql_path: Path, models_dir: Path) -> bool:
    """Modèle technique du dossier models/**/tmp (chemin relatif : indépendant de l'emplacement du dépôt)."""
    return "tmp" in sql_path.relative_to(models_dir).parts[:-1]


def _layer(sql_path: Path, models_dir: Path) -> str:
    parts = sql_path.relative_to(models_dir).parts
    if len(parts) == 1:
        return "marts"
    return {"stripe_financial_reports": "financial_reports",
            "standardized_models": "standardized"}.get(parts[0], parts[0])


def load_project(root: str | Path) -> DbtProject:
    root = Path(root)
    project_conf = yaml.safe_load((root / "dbt_project.yml").read_text(encoding="utf-8"))
    models_dir = root / "models"

    docs: dict[str, str] = {}
    for md in models_dir.rglob("*.md"):
        for name, body in DOC_BLOCK.findall(md.read_text(encoding="utf-8")):
            docs[name] = re.sub(r"\s+", " ", body).strip()

    sql_files = {p.stem: p for p in models_dir.rglob("*.sql")}
    models: dict[str, Model] = {}
    sources: dict[str, SourceTable] = {}

    for yml in sorted(models_dir.rglob("*.yml")):
        conf = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
        rel = str(yml.relative_to(root))
        for node in conf.get("models") or []:
            name = node["name"]
            sql = sql_files.get(name)
            models[name] = Model(
                name=name, path=rel,
                sql_path=str(sql.relative_to(root)) if sql else "",
                layer=_layer(sql, models_dir) if sql else "",
                description=_clean(node.get("description"), docs),
                tests=_tests(node), columns=_columns(node, docs))
        for src in conf.get("sources") or []:
            for table in src.get("tables") or []:
                st = SourceTable(src["name"], table["name"], rel,
                                 _clean(table.get("description"), docs), _columns(table, docs))
                sources[st.fqn] = st

    # Modèles présents en SQL mais non documentés (hors modèles techniques *_tmp)
    for name, sql in sql_files.items():
        if name not in models and not _is_tmp(sql, models_dir):
            models[name] = Model(name=name, path="", sql_path=str(sql.relative_to(root)),
                                 layer=_layer(sql, models_dir))

    edges = _lineage(sql_files, project_conf, models_dir)
    return DbtProject(root, project_conf.get("name", root.name), models, sources, edges, docs)


def _lineage(sql_files: dict[str, Path], project_conf: dict, models_dir: Path) -> set[tuple[str, str]]:
    """Arêtes amont → aval. Les modèles *_tmp sont fusionnés avec leur source pour garder un graphe lisible."""
    vars_conf = (project_conf.get("vars") or {})
    pkg_vars = vars_conf.get(project_conf.get("name", ""), {}) if isinstance(vars_conf, dict) else {}
    var_to_source = {}
    for var, value in (pkg_vars or {}).items():
        m = SOURCE_CALL.search(str(value))
        if m:
            var_to_source[var] = f"source:{m.group(1)}.{m.group(2)}"

    upstream: dict[str, set[str]] = {}
    for name, path in sql_files.items():
        sql = path.read_text(encoding="utf-8")
        ups = set(REF_CALL.findall(sql))
        ups |= {f"source:{s}.{t}" for s, t in SOURCE_CALL.findall(sql)}
        idents = set(TABLE_IDENTIFIER.findall(sql))
        # Identifiant calculé en Jinja ({% set price_or_plan = 'price' if … else 'plan' %}) : toutes les branches
        sets = dict(JINJA_SET.findall(sql))
        for var in TABLE_IDENTIFIER_VAR.findall(sql):
            if var in sets:
                expr = sets[var]
                idents |= set(re.findall(r"""^\s*['"](\w+)['"]""", expr)) | set(re.findall(r"""else\s+['"](\w+)['"]""", expr))
        for ident in idents:
            ups.add(var_to_source.get(ident, f"source:{project_conf.get('name', 'src')}.{ident}"))
        upstream[name] = ups - {name}

    tmp = {n for n, p in sql_files.items() if _is_tmp(p, models_dir)}
    edges: set[tuple[str, str]] = set()
    for name, ups in upstream.items():
        if name in tmp:
            continue
        for up in ups:
            for real in (upstream.get(up, {up}) if up in tmp else {up}):
                edges.add((real, name))
    return edges
