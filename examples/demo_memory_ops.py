from __future__ import annotations

import os
from typing import List, Tuple

from ..context_engine import ContextEngine
from ..memory.index import tokenize
from ..models import MemoryItem


def print_ops(title: str, lines: List[str]) -> None:
    print(f"\n== {title} ==")
    for ln in lines:
        print("- ", ln)


def seed_if_empty(engine: ContextEngine) -> None:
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

    # Minimal CKG
    for node in ["invoice", "large", "policy", "risk", "fraud", "late", "delivery", "dual", "approval"]:
        engine.ckg.add_node(node)
    engine.add_causal_edge("large", "risk", 0.7, "size->risk")
    engine.add_causal_edge("risk", "fraud", 0.6, "risk->fraud")
    engine.add_causal_edge("invoice", "policy", 0.5, "needs-policy")
    engine.add_causal_edge("late", "penalty", 0.4, "late->penalty")
    engine.add_causal_edge("large", "dual", 0.6, "large->dual")
    engine.add_causal_edge("dual", "approval", 0.9, "dual->approval")


def main() -> None:
    data_dir = os.path.join(os.getcwd(), "neuro_context_data_ops")
    engine = ContextEngine(persistence_dir=data_dir)
    seed_if_empty(engine)

    query = "Should we approve Vendor X’s ₹10M invoice despite recent delays?"

    # PUSH (short-term capture) — store the current task context as an episodic trace
    capture = MemoryItem(
        id="session.capture",
        kind="event",
        content=f"User asked: {query}",
        tags={"session", "query", "invoice", "vendorX"},
    )
    engine.add_episodic(capture)

    print_ops(
        "PUSH (Short-term → Episodic)",
        [
            "Captured current query as an episodic event for replay and audit.",
            f"Item id=session.capture, tags={sorted(list(capture.tags))}",
            "Persisted to JSONL as part of long-term store.",
        ],
    )

    # PULL — inspect top candidates from both stores
    epi_top = engine.episodic.search(query, top_k=5)
    sem_top = engine.semantic.search(query, top_k=5)
    print_ops(
        "PULL (Retrieve candidates)",
        [
            f"Episodic top IDs: {[it.id for it, _ in epi_top]}",
            f"Semantic top IDs: {[it.id for it, _ in sem_top]}",
            "Heuristics: token overlap + recency; CKG will steer next stage.",
        ],
    )

    # PLAN — build working memory via MCTS-like selection
    bundle = engine.select_context(query)
    print_ops(
        "WORKING MEMORY (Selected bundle)",
        [
            f"Chosen context item IDs: {bundle.ids()}",
            f"Score: {bundle.score.__dict__} total={round(bundle.score.total(), 3)}",
            "Why: balances coherence, compliance (policies), risk coverage, and size.",
        ],
    )

    # Simulate an answer and persist the outcome
    decision_text = (
        "Recommendation: Require dual approval and risk review due to large amount and recent late deliveries."
    )
    decision = MemoryItem(
        id="session.decision",
        kind="event",
        content=decision_text,
        tags={"decision", "approval", "risk", "policy"},
    )
    engine.add_episodic(decision)

    # Optional structural learning: strengthen a causal link if evidence suggests
    # e.g., late deliveries often co-occur with dual approval workflow
    engine.add_causal_edge("late", "dual", 0.55, "observed: delays => dual approval")

    print_ops(
        "PUSH (Outcome → Long-term)",
        [
            "Stored decision trace in episodic memory for future audits and retrieval.",
            "Updated CKG with 'late → dual' edge (p≈0.55) to bias future searches toward compliance when delays exist.",
            "Both are persisted to JSONL for long-term recall.",
        ],
    )

    # Show final prompt (what the LLM would see)
    prompt = engine.build_prompt(query, bundle)
    print("\n--- Final Prompt to LLM (Working Memory) ---\n")
    print(prompt)


if __name__ == "__main__":
    main()

