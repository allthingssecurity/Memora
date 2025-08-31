from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Iterable, List, Sequence, Tuple

from ..models import MemoryItem


WORD_RE = re.compile(r"[\w$€₹%.-]+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in WORD_RE.findall(text)]


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def time_decay(ts: datetime, now: datetime | None = None, half_life_hours: float = 24.0) -> float:
    now = now or datetime.now(timezone.utc)
    age_hours = (now - ts).total_seconds() / 3600.0
    if age_hours <= 0:
        return 1.0
    return 0.5 ** (age_hours / max(half_life_hours, 1e-6))


def similarity(query: str, item: MemoryItem) -> float:
    q_tokens = tokenize(query)
    c_tokens = tokenize(item.content) + [*item.tags]
    base = jaccard(q_tokens, c_tokens)
    decay = time_decay(item.timestamp)
    return base * (0.5 + 0.5 * decay) * item.weight


def rank_candidates(query: str, items: Sequence[MemoryItem], top_k: int = 20) -> List[Tuple[MemoryItem, float]]:
    scored = [(it, similarity(query, it)) for it in items]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [s for s in scored if s[1] > 0][:top_k]

