from __future__ import annotations

import os

from ..clients import OpenAIClient
from ..context_engine import ContextEngine
from ..models import MemoryItem


def seed_demo_data(engine: ContextEngine) -> None:
    # Only seed if stores are empty
    if engine.episodic.all() or engine.semantic.all():
        return

    for node in ["invoice", "large", "policy", "risk", "fraud", "late", "delivery", "dual", "approval"]:
        engine.ckg.add_node(node)
    engine.add_causal_edge("large", "risk", 0.7, "size->risk")
    engine.add_causal_edge("risk", "fraud", 0.6, "risk->fraud")
    engine.add_causal_edge("invoice", "policy", 0.5, "needs-policy")
    engine.add_causal_edge("late", "penalty", 0.4, "late->penalty")
    engine.add_causal_edge("large", "dual", 0.6, "large->dual")
    engine.add_causal_edge("dual", "approval", 0.9, "dual->approval")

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


def main() -> None:
    data_dir = os.path.join(os.getcwd(), "neuro_context_data")
    engine = ContextEngine(persistence_dir=data_dir)
    seed_demo_data(engine)

    query = "Approve Vendor X’s ₹10M invoice?"
    bundle = engine.select_context(query)
    prompt = engine.build_prompt(query, bundle)

    client = OpenAIClient()
    answer = client.chat_complete(prompt)

    print("Selected IDs:", bundle.ids())
    print("Answer:\n", answer)


if __name__ == "__main__":
    main()

