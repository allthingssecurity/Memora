Neuro-Inspired Context Engineering for LLMs
=================================================

This package provides a modular, brain-inspired memory layer for LLMs that treats
context selection as a search problem guided by a probabilistic Causal Knowledge Graph (CKG).

Key ideas
- Working memory vs. episodic (hippocampus) vs. semantic (neocortex)
- MCTS-like stochastic search over candidate memory bundles
- Verifier-guided scoring (coherence, compliance, risk coverage, efficiency)
- Hooks to compose an LLM prompt from optimized context

Quick start
-----------

```bash
python -m neuro_context.examples.demo_invoice
```

This runs a demo of the invoice-approval scenario and prints the selected
context bundle and an example prompt you can pass to an LLM.


Using OpenAI (optional)
-----------------------

1) Export your API key as an environment variable (do not hard-code secrets):

```bash
export OPENAI_API_KEY="<your_api_key_here>"
```

2) Run the OpenAI example, which will persist data to `./neuro_context_data` (JSONL):

```bash
python -m neuro_context.examples.run_with_openai
```

Files created for persistence:
- `neuro_context_data/episodic.jsonl`
- `neuro_context_data/semantic.jsonl`
- `neuro_context_data/ckg_edges.jsonl`
