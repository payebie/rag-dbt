"""Lignage du projet dbt : calculé à partir du graphe, jamais deviné par le modèle de langage."""
from __future__ import annotations

from collections import defaultdict, deque


class Lineage:
    def __init__(self, edges: set[tuple[str, str]]):
        self.parents: dict[str, set[str]] = defaultdict(set)
        self.children: dict[str, set[str]] = defaultdict(set)
        for up, down in edges:
            self.parents[down].add(up)
            self.children[up].add(down)

    def _walk(self, start: str, graph: dict[str, set[str]], depth: int | None) -> list[str]:
        seen, order, queue = {start}, [], deque([(start, 0)])
        while queue:
            node, d = queue.popleft()
            if depth is not None and d >= depth:
                continue
            for nxt in sorted(graph.get(node, ())):
                if nxt not in seen:
                    seen.add(nxt)
                    order.append(nxt)
                    queue.append((nxt, d + 1))
        return order

    def upstream(self, node: str, depth: int | None = None) -> list[str]:
        """Tout ce dont `node` dépend (sources comprises), du plus proche au plus lointain."""
        return self._walk(node, self.parents, depth)

    def downstream(self, node: str, depth: int | None = None) -> list[str]:
        """Tout ce qui dépend de `node`."""
        return self._walk(node, self.children, depth)

    def describe(self, node: str) -> str:
        """Phrase factuelle utilisée comme chunk de lignage."""
        direct_up = sorted(self.parents.get(node, ()))
        direct_down = sorted(self.children.get(node, ()))
        sources = [n for n in self.upstream(node) if n.startswith("source:")]
        parts = [f"Lineage of {node}."]
        parts.append(f"Directly built from: {', '.join(direct_up) or 'nothing'}.")
        parts.append(f"Directly used by: {', '.join(direct_down) or 'no other model'}.")
        if sources:
            parts.append(f"Raw sources upstream: {', '.join(s.removeprefix('source:') for s in sources)}.")
        return " ".join(parts)
