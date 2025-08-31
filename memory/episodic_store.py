from __future__ import annotations

from typing import List, Sequence, Tuple

from ..models import MemoryItem
from .index import rank_candidates


class EpisodicStore:
    def __init__(self) -> None:
        self._items: List[MemoryItem] = []

    def add(self, item: MemoryItem) -> None:
        self._items.append(item)

    def all(self) -> List[MemoryItem]:
        return list(self._items)

    def search(self, query: str, top_k: int = 20) -> List[Tuple[MemoryItem, float]]:
        return rank_candidates(query, self._items, top_k=top_k)

