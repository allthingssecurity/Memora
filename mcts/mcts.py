from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Sequence, Tuple, Optional

from ..ckg import CausalKnowledgeGraph
from ..memory.index import tokenize
from ..models import ContextBundle, MemoryItem, Score
from ..verifiers import score_bundle


class MCTSPlanner:
    """
    Lightweight, stochastic planner approximating MCTS over context bundles.

    - Expands candidate pool by relevance to query and CKG guidance
    - Samples bundle subsets (progressive widening)
    - Scores via verifiers; keeps best
    """

    def __init__(self, ckg: CausalKnowledgeGraph, max_items: int = 6, iterations: int = 200, seed: int | None = 42):
        self.ckg = ckg
        self.max_items = max_items
        self.iterations = iterations
        self.rng = random.Random(seed)

    def _rank_with_ckg(self, query: str, items: Sequence[Tuple[MemoryItem, float]]):
        q_tokens = tokenize(query)
        ranked: List[Tuple[MemoryItem, float, float, float]] = []
        for it, base_score in items:
            ckg_rel = self.ckg.relevance_to_query(q_tokens, it.tags or [])
            combined = 0.6 * base_score + 0.4 * ckg_rel
            ranked.append((it, combined, base_score, ckg_rel))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked

    def _sample_bundle(self, pool: Sequence[MemoryItem], min_items: int = 2) -> List[MemoryItem]:
        k = self.rng.randint(min_items, max(min(self.max_items, len(pool)), min_items))
        # Bias sampling toward top of pool
        weights = [1.0 / (i + 1) for i in range(len(pool))]
        items = self.rng.choices(pool, weights=weights, k=k)
        # Deduplicate while keeping order
        seen, uniq = set(), []
        for it in items:
            if it.id not in seen:
                uniq.append(it)
                seen.add(it.id)
        return uniq

    def plan(self, query: str, candidate_scored: Sequence[Tuple[MemoryItem, float]], debug: Optional[Dict] = None) -> ContextBundle:
        ranked = self._rank_with_ckg(query, candidate_scored)[:50]
        pool = [it for it, _combined, _base, _ckg in ranked]
        best: ContextBundle | None = None

        if debug is not None:
            debug["ranked_candidates"] = [
                {
                    "id": it.id,
                    "kind": it.kind,
                    "tags": sorted(list(it.tags)),
                    "score_combined": round(combined, 4),
                    "score_base": round(base, 4),
                    "score_ckg": round(ckg, 4),
                }
                for it, combined, base, ckg in ranked[:15]
            ]
            debug["samples"] = []

        for i in range(max(10, self.iterations)):
            bundle_items = self._sample_bundle(pool)
            s = score_bundle(query, bundle_items)
            if debug is not None and i < 10:
                debug["samples"].append(
                    {
                        "bundle_ids": [b.id for b in bundle_items],
                        "score": {
                            "coherence": round(s.coherence, 4),
                            "compliance": s.compliance,
                            "risk_coverage": s.risk_coverage,
                            "efficiency": round(s.efficiency, 4),
                            "total": round(s.total(), 4),
                        },
                    }
                )

            bundle = ContextBundle(items=bundle_items, score=s, rationale="stochastic search over candidates")
            if best is None or s.total() > best.score.total():
                best = bundle

        if debug is not None and best is not None:
            debug["best"] = {
                "bundle_ids": best.ids(),
                "score": {
                    "coherence": round(best.score.coherence, 4),
                    "compliance": best.score.compliance,
                    "risk_coverage": best.score.risk_coverage,
                    "efficiency": round(best.score.efficiency, 4),
                    "total": round(best.score.total(), 4),
                },
            }

        return best or ContextBundle(items=pool[: min(3, len(pool))], score=Score(), rationale="fallback")
