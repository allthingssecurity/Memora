from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple


class CausalKnowledgeGraph:
    def __init__(self) -> None:
        self.nodes: Set[str] = set()
        # (src -> list[(dst, prob, label)])
        self._out: Dict[str, List[Tuple[str, float, Optional[str]]]] = defaultdict(list)

    def add_node(self, node: str) -> None:
        self.nodes.add(node)

    def add_edge(self, src: str, dst: str, prob: float = 0.5, label: Optional[str] = None) -> None:
        self.add_node(src)
        self.add_node(dst)
        self._out[src].append((dst, max(0.0, min(1.0, prob)), label))

    def neighbors(self, node: str) -> List[Tuple[str, float, Optional[str]]]:
        return self._out.get(node, [])

    def relevance_to_query(self, query_terms: Iterable[str], candidate_tags: Iterable[str]) -> float:
        # Simple heuristic: overlap between candidate tags and graph nodes related to query terms
        qset = {t.lower() for t in query_terms}
        cset = {t.lower() for t in candidate_tags}
        if not qset or not cset:
            return 0.0
        # Expand query terms one hop through the graph
        expanded: Set[str] = set(qset)
        for t in list(qset):
            for n, p, _ in self.neighbors(t):
                if p > 0.1:
                    expanded.add(n.lower())
        inter = expanded & cset
        if not expanded:
            return 0.0
        return len(inter) / len(expanded)

