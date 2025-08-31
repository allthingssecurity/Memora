from __future__ import annotations

import os
from typing import List

from ..clients import OpenAIClient
from ..context_engine import ContextEngine
from ..clients.openai_client import OpenAIClient
from ..models import MemoryItem


DATA_DIR = os.path.join(os.getcwd(), "neuro_context_data_sap")


def println(title: str, lines: List[str]) -> None:
    print(f"\n== {title} ==")
    for ln in lines:
        print("- ", ln)


def seed_semantic(engine: ContextEngine) -> None:
    if engine.semantic.all():
        return
    engine.add_semantic(
        MemoryItem(
            id="policy.emergency_procurement",
            kind="policy",
            content="Emergency Procurement (EP-12): For critical materials, expedited orders require dual approval and finance sign-off.",
            tags={"policy", "emergency", "procurement", "dual", "approval", "critical_material"},
        )
    )
    engine.add_semantic(
        MemoryItem(
            id="policy.buffer_stock",
            kind="policy",
            content="Critical Material Buffer (CM-7): Maintain ≥14 days buffer; trigger expedite when forecasted coverage < 7 days.",
            tags={"policy", "buffer", "stock", "critical_material", "expedite"},
        )
    )
    engine.add_semantic(
        MemoryItem(
            id="policy.supplier_eval",
            kind="policy",
            content="Supplier Evaluation (SE-9): ≥3 late deliveries in a quarter triggers probation and sourcing review.",
            tags={"policy", "supplier", "evaluation", "late", "probation"},
        )
    )


def seed_ckg(engine: ContextEngine) -> None:
    # Add nodes and causal edges relevant to SAP procurement
    for n in [
        "shortage",
        "expedite",
        "premium_cost",
        "critical_material",
        "dual",
        "approval",
        "geo_risk",
        "delay",
        "late",
        "probation",
        "backorder",
        "split_shipment",
        "reschedule",
        "overtime_cost",
    ]:
        engine.ckg.add_node(n)

    edges = [
        ("shortage", "expedite", 0.7, "shortage->expedite"),
        ("expedite", "premium_cost", 0.8, "expedite->premium_cost"),
        ("critical_material", "dual", 0.7, "critical->dual"),
        ("dual", "approval", 0.9, "dual->approval"),
        ("geo_risk", "delay", 0.5, "geo->delay"),
        ("delay", "late", 0.6, "delay->late"),
        ("late", "probation", 0.6, "late->probation"),
        ("shortage", "backorder", 0.7, "shortage->backorder"),
        ("split_shipment", "reschedule", 0.6, "split->reschedule"),
        ("reschedule", "overtime_cost", 0.5, "resched->overtime"),
    ]
    for src, dst, p, label in edges:
        engine.add_causal_edge(src, dst, p, label)


def session(engine: ContextEngine, title: str, query: str, episodic_events: List[MemoryItem], reinforce_edges=None):
    print(f"\n==== {title} ====")
    # Push episodic events
    for it in episodic_events:
        engine.add_episodic(it)
    # Capture session query
    engine.add_episodic(
        MemoryItem(
            id=f"{title}.capture",
            kind="event",
            content=f"User asked: {query}",
            tags={"session", title, *[t for e in episodic_events for t in (e.tags or set())]},
        )
    )

    # Select context with MCTS debug
    bundle, dbg = engine.select_context_with_debug(query)
    println(
        "MCTS Ranking (top)",
        [
            f"{r['id']} base={r['score_base']} ckg={r['score_ckg']} combined={r['score_combined']} tags={r['tags']}"
            for r in dbg.get("ranked_candidates", [])
        ],
    )
    println(
        "MCTS Samples (first 5)",
        [
            f"ids={s['bundle_ids']} score={s['score']}" for s in dbg.get("samples", [])[:5]
        ],
    )
    score_dict = {
        "coh": round(bundle.score.coherence, 3),
        "comp": bundle.score.compliance,
        "risk": bundle.score.risk_coverage,
        "eff": round(bundle.score.efficiency, 3),
        "total": round(bundle.score.total(), 3),
    }
    println(
        "Selected Working Memory",
        [
            f"ids={bundle.ids()}",
            f"score={score_dict}",
        ],
    )

    # Build long prompt and call OpenAI
    prompt = engine.build_prompt(query, bundle)
    prompt += "\nNote: Provide actionable steps for SAP S/4HANA Procurement and Planning."
    client = OpenAIClient()
    try:
        answer = client.chat_complete(prompt)
    except Exception as e:
        answer = f"[OpenAI error: {e}]"
    println("LLM Answer", [answer])

    # Persist outcome and reinforce causal edges if any
    engine.add_episodic(
        MemoryItem(
            id=f"{title}.decision",
            kind="event",
            content=f"Decision based on answer: {answer[:160]}…",
            tags={"decision", title},
        )
    )
    if reinforce_edges:
        for (src, dst, p, label) in reinforce_edges:
            engine.add_causal_edge(src, dst, p, label)

    # Show relevant CKG neighbors for key nodes
    for node in ["shortage", "late", "critical_material", "split_shipment"]:
        neigh = [(d, round(p, 2)) for (d, p, _l) in engine.ckg._out.get(node, [])]
        println(f"CKG neighbors: {node}", [str(neigh)])

    return bundle, dbg, answer


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    use_llm_planner = os.environ.get("USE_LLM_PLANNER", "0") == "1"
    engine = ContextEngine(persistence_dir=DATA_DIR, use_llm_planner=use_llm_planner, openai_client=OpenAIClient())
    seed_semantic(engine)
    seed_ckg(engine)

    # Session 1: Supply risk alert for critical material
    s1_events = [
        MemoryItem(
            id="s1.stock",
            kind="fact",
            content="M-4711 (critical) coverage: 5 days; forecast demand rising.",
            tags={"shortage", "critical_material", "M-4711"},
        ),
        MemoryItem(
            id="s1.supplier_risk",
            kind="fact",
            content="Supplier Y geo risk index: High; port congestion likely.",
            tags={"geo_risk", "supplierY"},
        ),
    ]
    session(engine, "S1", "Supply risk for M-4711 — what actions?", s1_events, reinforce_edges=[("geo_risk", "delay", 0.6, "reinforce: risk->delay")])

    # Session 2: Create PR for 20k units; can we fast-track without dual approval?
    s2_events = [
        MemoryItem(
            id="s2.pr",
            kind="event",
            content="Created Purchase Requisition PR-202 for 20k units of M-4711.",
            tags={"PR-202", "M-4711", "critical_material"},
        )
    ]
    session(engine, "S2", "Fast-track PR-202 for 20k M-4711 without dual approval?", s2_events)

    # Session 3: Split shipment proposal
    s3_events = [
        MemoryItem(
            id="s3.proposal",
            kind="event",
            content="Supplier Y proposes split shipment: 8k now, 12k in 10 days.",
            tags={"split_shipment", "supplierY"},
        ),
        MemoryItem(
            id="s3.prod_order",
            kind="fact",
            content="Production Order MO-9921 requires full 20k by next Monday.",
            tags={"MO-9921", "schedule"},
        ),
    ]
    session(engine, "S3", "Impact of split shipment on MO-9921 schedule and costs?", s3_events, reinforce_edges=[("split_shipment", "reschedule", 0.65, "observed: split->resched")])

    # Session 4: Goods receipt partial; backorder
    s4_events = [
        MemoryItem(
            id="s4.gr",
            kind="event",
            content="Goods Receipt: 8k units for PR-202 posted; backorder 12k.",
            tags={"backorder", "PR-202"},
        )
    ]
    session(engine, "S4", "We received 8k; 12k backorder — next best steps?", s4_events)

    # Session 5: Quarterly supplier evaluation
    s5_events = [
        MemoryItem(
            id="s5.history",
            kind="event",
            content="Supplier Y had 3 late deliveries this quarter; one expedited shipment incurred premium freight.",
            tags={"late", "supplierY", "premium_cost"},
        )
    ]
    session(engine, "S5", "Supplier Y evaluation — retain approved status or probation?", s5_events, reinforce_edges=[("late", "probation", 0.7, "reinforce: late->probation")])

    print("\nAll sessions complete. Data persisted to:", DATA_DIR)


if __name__ == "__main__":
    main()
