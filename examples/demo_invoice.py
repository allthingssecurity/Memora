from __future__ import annotations

from datetime import timedelta

from ..context_engine import ContextEngine
from ..models import MemoryItem


def main() -> None:
    engine = ContextEngine()

    # Build Causal Knowledge Graph
    for node in ["invoice", "large", "policy", "risk", "fraud", "late", "delivery", "dual", "approval"]:
        engine.ckg.add_node(node)
    engine.add_causal_edge("large", "risk", 0.7, "size->risk")
    engine.add_causal_edge("risk", "fraud", 0.6, "risk->fraud")
    engine.add_causal_edge("invoice", "policy", 0.5, "needs-policy")
    engine.add_causal_edge("late", "penalty", 0.4, "late->penalty")
    engine.add_causal_edge("large", "dual", 0.6, "large->dual")
    engine.add_causal_edge("dual", "approval", 0.9, "dual->approval")

    # Populate semantic memory (policies, rules)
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

    # Populate episodic memory (events, vendor history)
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
            id="market.supply_chain",
            kind="fact",
            content="Regional supply chain disruptions increase delivery risk.",
            tags={"risk", "supply", "chain"},
        )
    )

    # The current invoice
    amount = 10_000_000
    engine.add_episodic(
        MemoryItem(
            id="invoice.current",
            kind="fact",
            content=f"Invoice request: Vendor X, amount ₹{amount:,} (large).",
            tags={"invoice", "vendorX", "large"},
        )
    )

    query = "Approve Vendor X’s ₹10M invoice?"
    bundle = engine.select_context(query)
    prompt = engine.build_prompt(query, bundle)

    print("Selected item IDs:", bundle.ids())
    print("Score components:", bundle.score.__dict__, "total=", round(bundle.score.total(), 3))
    print("\n--- Prompt ---\n")
    print(prompt)


if __name__ == "__main__":
    main()

