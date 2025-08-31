from __future__ import annotations

from typing import Iterable, List

from .memory.index import tokenize
from .models import MemoryItem, Score


def _bundle_tokens(items: Iterable[MemoryItem]) -> set[str]:
    toks: set[str] = set()
    for it in items:
        toks.update(tokenize(it.content))
        toks.update({t.lower() for t in it.tags})
    return toks


def score_bundle(query: str, items: List[MemoryItem]) -> Score:
    if not items:
        return Score()

    q_tokens = set(tokenize(query))
    b_tokens = _bundle_tokens(items)

    # Coherence: token overlap normalized
    inter = len(q_tokens & b_tokens)
    union = len(q_tokens | b_tokens) or 1
    coherence = inter / union

    # Compliance: does bundle include any policy item?
    has_policy = any(it.kind.lower() == "policy" for it in items)
    compliance = 1.0 if has_policy else 0.0

    # Risk coverage: includes anomaly/risk tags if any are present in dataset-like bundle
    risk_tags = {"risk", "anomaly", "fraud", "late", "delay"}
    has_risk = any(tag.lower() in risk_tags for it in items for tag in it.tags)
    risk_coverage = 1.0 if has_risk else 0.0

    # Efficiency: prefer smaller bundles
    size = len(items)
    efficiency = max(0.0, 1.0 - (size - 1) * 0.15)  # ~linear penalty

    return Score(
        coherence=coherence,
        compliance=compliance,
        risk_coverage=risk_coverage,
        efficiency=efficiency,
    )

