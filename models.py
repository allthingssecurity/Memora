from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Set


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class MemoryItem:
    id: str
    kind: str  # e.g., "event", "fact", "policy"
    content: str
    tags: Set[str] = field(default_factory=set)
    timestamp: datetime = field(default_factory=utc_now)
    weight: float = 1.0
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class Score:
    coherence: float = 0.0
    compliance: float = 0.0
    risk_coverage: float = 0.0
    efficiency: float = 0.0

    def total(self, weights: Optional[Dict[str, float]] = None) -> float:
        if not weights:
            weights = {
                "coherence": 0.35,
                "compliance": 0.25,
                "risk_coverage": 0.25,
                "efficiency": 0.15,
            }
        return (
            self.coherence * weights.get("coherence", 0)
            + self.compliance * weights.get("compliance", 0)
            + self.risk_coverage * weights.get("risk_coverage", 0)
            + self.efficiency * weights.get("efficiency", 0)
        )


@dataclass
class ContextBundle:
    items: List[MemoryItem]
    score: Score
    rationale: str = ""

    def ids(self) -> List[str]:
        return [m.id for m in self.items]

