from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from ..clients.openai_client import OpenAIClient
from ..memory.index import tokenize
from ..models import ContextBundle, MemoryItem, Score
from ..verifiers import score_bundle


def _truncate(text: str, max_len: int = 240) -> str:
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def _extract_json_block(text: str) -> Dict:
    import json, re

    # Find the first {...} JSON object in the response
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError(f"No JSON found in response: {text!r}")
    s = m.group(0)
    return json.loads(s)


class LLMGuidedPlanner:
    """
    Greedy, LLM-guided planner using the LLM as both policy and value network.

    - Policy: rank remaining candidates given the current bundle
    - Value: estimate bundle utility on coherence/compliance/risk/efficiency
    - Stops when score gain plateaus or max_items reached
    """

    def __init__(self, client: OpenAIClient, max_items: int = 6, min_gain: float = 0.02) -> None:
        self.client = client
        self.max_items = max_items
        self.min_gain = min_gain

    def _policy(self, query: str, chosen: Sequence[MemoryItem], remaining: Sequence[Tuple[MemoryItem, float]]):
        items_json = [
            {
                "id": it.id,
                "kind": it.kind,
                "tags": sorted(list(it.tags)),
                "content": _truncate(it.content),
                "base_score": round(base, 4),
            }
            for it, base in remaining[:20]
        ]
        chosen_json = [
            {
                "id": it.id,
                "kind": it.kind,
                "tags": sorted(list(it.tags)),
                "content": _truncate(it.content),
            }
            for it in chosen
        ]
        prompt = (
            "You are selecting memory items to optimize an LLM's working context.\n"
            "Given a user query, a partial chosen set, and remaining candidates, return a JSON object with 'scores' mapping candidate id to a float in [0,1], higher means more useful next.\n"
            "Only output JSON.\n\n"
            f"Query: {query}\nChosen: {chosen_json}\nCandidates: {items_json}\n\n"
            "Respond as: {\"scores\": {\"id\": float, ...}}"
        )
        raw = self.client.chat_complete(prompt, model="gpt-4o-mini")
        try:
            data = _extract_json_block(raw)
            scores: Dict[str, float] = {k: float(v) for k, v in (data.get("scores") or {}).items()}
            return scores
        except Exception:
            # Fallback: equal scores
            return {it.id: 0.5 for it, _ in remaining}

    def _value(self, query: str, chosen: Sequence[MemoryItem]) -> Score:
        chosen_json = [
            {
                "id": it.id,
                "kind": it.kind,
                "tags": sorted(list(it.tags)),
                "content": _truncate(it.content),
            }
            for it in chosen
        ]
        prompt = (
            "You are scoring a context bundle for an LLM.\n"
            "Return JSON with fields coherence, compliance, risk_coverage, efficiency in [0,1]. Only output JSON.\n\n"
            f"Query: {query}\nBundle: {chosen_json}\n\n"
            "Respond as: {\"coherence\": float, \"compliance\": float, \"risk_coverage\": float, \"efficiency\": float}"
        )
        raw = self.client.chat_complete(prompt, model="gpt-4o-mini")
        try:
            data = _extract_json_block(raw)
            return Score(
                coherence=float(data.get("coherence", 0.0)),
                compliance=float(data.get("compliance", 0.0)),
                risk_coverage=float(data.get("risk_coverage", 0.0)),
                efficiency=float(data.get("efficiency", 0.0)),
            )
        except Exception:
            # Fallback to rule-based verifiers
            return score_bundle(query, list(chosen))

    def plan(self, query: str, candidate_scored: Sequence[Tuple[MemoryItem, float]], debug: Dict | None = None) -> ContextBundle:
        remaining = list(candidate_scored)
        chosen: List[MemoryItem] = []
        best_score: Score | None = None

        for _ in range(self.max_items):
            if not remaining:
                break
            # LLM policy ranks remaining
            priors = self._policy(query, chosen, remaining)
            if debug is not None:
                debug.setdefault("policy_steps", []).append(
                    {
                        "chosen": [c.id for c in chosen],
                        "priors": {rid: round(rv, 3) for rid, rv in list(priors.items())[:10]},
                    }
                )
            # Pick highest-scored id
            best_id = None
            best_prior = -1.0
            for it, base in remaining:
                p = priors.get(it.id, 0.0)
                if p > best_prior:
                    best_prior, best_id = p, it.id
            if best_id is None:
                break
            # Move item from remaining to chosen
            idx = next(i for i, (it, _) in enumerate(remaining) if it.id == best_id)
            it = remaining.pop(idx)[0]
            chosen.append(it)

            # LLM value evaluate current bundle
            s = self._value(query, chosen)
            if debug is not None:
                debug.setdefault("value_steps", []).append(
                    {
                        "bundle": [c.id for c in chosen],
                        "score": {
                            "coherence": round(s.coherence, 4),
                            "compliance": s.compliance,
                            "risk_coverage": s.risk_coverage,
                            "efficiency": round(s.efficiency, 4),
                            "total": round(s.total(), 4),
                        },
                    }
                )
            if best_score is None:
                best_score = s
            else:
                gain = s.total() - best_score.total()
                if gain < self.min_gain:
                    # Revert last if no gain and stop
                    chosen.pop()
                    break
                best_score = s

        final_score = best_score or score_bundle(query, chosen)
        if debug is not None:
            debug["best"] = {"bundle_ids": [c.id for c in chosen], "total": round(final_score.total(), 4)}
        return ContextBundle(items=list(chosen), score=final_score, rationale="llm-guided greedy selection")
