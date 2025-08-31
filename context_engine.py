from __future__ import annotations

from typing import List, Tuple, Optional

from .ckg import CausalKnowledgeGraph
from .llm_hooks import compose_prompt
from .mcts import MCTSPlanner
from .mcts.llm_guided import LLMGuidedPlanner
from .clients.openai_client import OpenAIClient
from .memory import EpisodicStore, SemanticStore
from .models import ContextBundle, MemoryItem
from .persistence.jsonl import JsonlPersistence


class ContextEngine:
    def __init__(self, persistence_dir: Optional[str] = None, use_llm_planner: bool = False, openai_client: Optional[OpenAIClient] = None) -> None:
        self.episodic = EpisodicStore()
        self.semantic = SemanticStore()
        self.ckg = CausalKnowledgeGraph()
        if use_llm_planner:
            self.planner = LLMGuidedPlanner(openai_client or OpenAIClient())
        else:
            self.planner = MCTSPlanner(self.ckg)
        self._persistence = JsonlPersistence(persistence_dir) if persistence_dir else None

        # Load persisted data if available
        if self._persistence:
            for it in self._persistence.load_memory(kind="episodic"):
                self.episodic.add(it)
            for it in self._persistence.load_memory(kind="semantic"):
                self.semantic.add(it)
            for src, dst, prob, label in self._persistence.load_ckg_edges():
                self.ckg.add_edge(src, dst, prob, label)

    # Ingestion
    def add_episodic(self, item: MemoryItem) -> None:
        self.episodic.add(item)
        if self._persistence:
            self._persistence.append_memory(item, kind="episodic")

    def add_semantic(self, item: MemoryItem) -> None:
        self.semantic.add(item)
        if self._persistence:
            self._persistence.append_memory(item, kind="semantic")

    def add_causal_edge(self, src: str, dst: str, prob: float = 0.5, label: str | None = None) -> None:
        self.ckg.add_edge(src, dst, prob, label)
        if self._persistence:
            self._persistence.append_ckg_edge(src, dst, prob, label)

    # Retrieval + planning
    def _collect_candidates(self, query: str, top_k: int = 30) -> List[Tuple[MemoryItem, float]]:
        e = self.episodic.search(query, top_k=top_k)
        s = self.semantic.search(query, top_k=top_k)
        # Merge and keep highest score per id
        best: dict[str, Tuple[MemoryItem, float]] = {}
        for it, sc in e + s:
            cur = best.get(it.id)
            if not cur or sc > cur[1]:
                best[it.id] = (it, sc)
        ranked = list(best.values())
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked

    def select_context(self, query: str) -> ContextBundle:
        candidates = self._collect_candidates(query)
        return self.planner.plan(query, candidates)

    def select_context_with_debug(self, query: str):
        candidates = self._collect_candidates(query)
        debug: dict = {}
        bundle = self.planner.plan(query, candidates, debug=debug)
        return bundle, debug

    # LLM hook
    def build_prompt(self, query: str, bundle: ContextBundle) -> str:
        return compose_prompt(query, bundle)
