from __future__ import annotations

from typing import List

from .models import ContextBundle, MemoryItem


def compose_prompt(query: str, bundle: ContextBundle) -> str:
    lines: List[str] = []
    lines.append("System: You are a precise, risk-aware assistant.")
    lines.append("Goal: Answer the user using only the provided context.")
    lines.append("")
    lines.append("Context:")
    for it in bundle.items:
        tags = f" tags={sorted(it.tags)}" if it.tags else ""
        lines.append(f"- [{it.kind}] {it.content}{tags}")
    lines.append("")
    lines.append(f"User Query: {query}")
    lines.append("Instructions: Provide a concise, justified answer. Cite which context items you used by index.")
    return "\n".join(lines)

