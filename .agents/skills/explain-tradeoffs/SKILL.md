---
name: explain-tradeoffs
description: Send compact optimization summary metrics to the Gemini API (with a 3-model fallback chain) to generate a concise plain-English executive memo for supply chain planners.
---

# Explain Trade-offs

- Assemble a compact structured summary payload containing only key metrics: optimal mix vs. baselines (100% spot and single-carrier), binding constraints, scenario cost spread, and the cost of risk diversification.
- Never send raw CSVs or ask the model to compute optimization math; restrict Gemini strictly to explaining solver outputs and trade-offs.
- Call the Gemini API through a 3-model fallback chain, reading credentials exclusively from environment variables or `.streamlit/secrets.toml` (never hardcoded).
- Enforce a per-session call cap in Live AI Mode and provide a deterministic, pre-formatted executive memo template for Demo Mode.
- Output a short, plain-English executive memo highlighting savings vs. baselines, top operational risks, and recommended next actions for planners.
