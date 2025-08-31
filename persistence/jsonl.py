from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Generator, Iterable, List, Optional, Tuple

from ..models import MemoryItem


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _item_to_json(item: MemoryItem) -> dict:
    d = asdict(item)
    d["timestamp"] = item.timestamp.isoformat()
    d["tags"] = sorted(list(item.tags))
    return d


def _item_from_json(d: dict) -> MemoryItem:
    ts = d.get("timestamp")
    timestamp = (
        datetime.fromisoformat(ts) if ts else datetime.now(timezone.utc)
    )
    tags = set(d.get("tags", []))
    return MemoryItem(
        id=d["id"],
        kind=d.get("kind", "fact"),
        content=d.get("content", ""),
        tags=tags,
        timestamp=timestamp,
        weight=float(d.get("weight", 1.0)),
        metadata=d.get("metadata", {}),
    )


class JsonlPersistence:
    def __init__(self, base_dir: Optional[str]) -> None:
        self.base_dir = base_dir
        if base_dir:
            _ensure_dir(base_dir)

    def _path(self, name: str) -> str:
        assert self.base_dir is not None
        return os.path.join(self.base_dir, name)

    # Memory persistence
    def append_memory(self, item: MemoryItem, kind: str) -> None:
        path = self._path(f"{kind}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(_item_to_json(item), ensure_ascii=False) + "\n")

    def load_memory(self, kind: str) -> Generator[MemoryItem, None, None]:
        path = self._path(f"{kind}.jsonl")
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    yield _item_from_json(data)
                except Exception:
                    continue

    # CKG edges persistence
    def append_ckg_edge(self, src: str, dst: str, prob: float, label: Optional[str]) -> None:
        path = self._path("ckg_edges.jsonl")
        rec = {"src": src, "dst": dst, "prob": float(prob), "label": label}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def load_ckg_edges(self) -> Generator[Tuple[str, str, float, Optional[str]], None, None]:
        path = self._path("ckg_edges.jsonl")
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    yield (
                        data.get("src", ""),
                        data.get("dst", ""),
                        float(data.get("prob", 0.5)),
                        data.get("label"),
                    )
                except Exception:
                    continue

