from __future__ import annotations

import json
import os
from typing import List

from ..clients import OpenAIClient
from ..context_engine import ContextEngine
from ..models import MemoryItem


DATA_DIR = os.path.join(os.getcwd(), "neuro_context_data_sessions")


def read_tail(path: str, n: int = 3) -> List[str]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    return [ln.rstrip("\n") for ln in lines[-n:]]


def seed(engine: ContextEngine) -> None:
    if not engine.semantic.all():
        engine.add_semantic(
            MemoryItem(
                id="policy.dual_approval",
                kind="policy",
                content="Invoices over ₹5M require dual approval per policy FIN-42.",
                tags={"invoice", "policy", "dual", "approval"},
            )
        )
        engine.add_semantic(
            MemoryItem(
                id="policy.late_penalty",
                kind="policy",
                content="Consistent late delivery triggers a penalty and risk review.",
                tags={"policy", "late", "delivery", "risk"},
            )
        )

    if not engine.episodic.all():
        engine.add_episodic(
            MemoryItem(
                id="vendorX.history",
                kind="event",
                content="Vendor X recorded 3 late deliveries in the past quarter.",
                tags={"vendorX", "late", "delivery", "anomaly"},
            )
        )
        engine.add_episodic(
            MemoryItem(
                id="invoice.current",
                kind="fact",
                content="Invoice request: Vendor X, amount ₹10,000,000 (large).",
                tags={"invoice", "vendorX", "large"},
            )
        )

    for node in ["invoice", "large", "policy", "risk", "fraud", "late", "delivery", "dual", "approval"]:
        engine.ckg.add_node(node)
    engine.add_causal_edge("large", "risk", 0.7, "size->risk")
    engine.add_causal_edge("risk", "fraud", 0.6, "risk->fraud")
    engine.add_causal_edge("invoice", "policy", 0.5, "needs-policy")
    engine.add_causal_edge("late", "penalty", 0.4, "late->penalty")
    engine.add_causal_edge("large", "dual", 0.6, "large->dual")
    engine.add_causal_edge("dual", "approval", 0.9, "dual->approval")


def maybe_call_openai(prompt: str) -> str:
    if not os.environ.get("OPENAI_API_KEY"):
        return "[OpenAI call skipped: set OPENAI_API_KEY to enable]"
    client = OpenAIClient()
    try:
        return client.chat_complete(prompt)
    except Exception as e:
        return f"[OpenAI error: {e}]"


def print_persistence_snapshot() -> None:
    epi = os.path.join(DATA_DIR, "episodic.jsonl")
    sem = os.path.join(DATA_DIR, "semantic.jsonl")
    edges = os.path.join(DATA_DIR, "ckg_edges.jsonl")
    print("\n--- Persistence Snapshot (tail) ---")
    print("episodic.jsonl:")
    for ln in read_tail(epi):
        print(" ", ln)
    print("semantic.jsonl:")
    for ln in read_tail(sem):
        print(" ", ln)
    print("ckg_edges.jsonl:")
    for ln in read_tail(edges):
        print(" ", ln)


def session_one() -> None:
    print("\n=== Session 1 ===")
    engine = ContextEngine(persistence_dir=DATA_DIR)
    seed(engine)

    query = "Should we approve Vendor X’s ₹10M invoice given late deliveries?"
    # Push current query as episodic capture
    engine.add_episodic(
        MemoryItem(
            id="s1.capture",
            kind="event",
            content=f"User asked: {query}",
            tags={"session1", "invoice", "vendorX", "late"},
        )
    )

    bundle = engine.select_context(query)
    print("Selected IDs:", bundle.ids())
    prompt = engine.build_prompt(query, bundle)
    print("\n--- Prompt (S1) ---\n", prompt)
    answer = maybe_call_openai(prompt)
    print("\n--- OpenAI Answer (S1) ---\n", answer)

    # Persist outcome and update CKG
    engine.add_episodic(
        MemoryItem(
            id="s1.decision",
            kind="event",
            content="Decision: Require dual approval and risk review due to size and late deliveries.",
            tags={"decision", "dual", "approval", "risk", "late"},
        )
    )
    engine.add_causal_edge("late", "dual", 0.55, "observed: delays => dual")

    print_persistence_snapshot()


def session_two() -> None:
    print("\n=== Session 2 (new process, reload persistence) ===")
    engine = ContextEngine(persistence_dir=DATA_DIR)

    # Inspect that 'late' now points to 'dual' in CKG
    late_neighbors = [(dst, prob) for (dst, prob, _label) in engine.ckg._out.get("late", [])]
    print("CKG late-> neighbors:", late_neighbors)

    query = "Fast-track Vendor X’s ₹8M invoice despite late deliveries?"
    engine.add_episodic(
        MemoryItem(
            id="s2.capture",
            kind="event",
            content=f"User asked: {query}",
            tags={"session2", "invoice", "vendorX", "late"},
        )
    )

    bundle = engine.select_context(query)
    print("Selected IDs:", bundle.ids())
    prompt = engine.build_prompt(query, bundle)
    print("\n--- Prompt (S2) ---\n", prompt)
    answer = maybe_call_openai(prompt)
    print("\n--- OpenAI Answer (S2) ---\n", answer)

    print_persistence_snapshot()


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    session_one()
    session_two()


if __name__ == "__main__":
    main()

