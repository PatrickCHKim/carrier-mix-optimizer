---
name: optimize-mix
description: Formulate and solve a multi-scenario carrier-mix MILP using scipy.optimize.milp (HiGHS) to minimize expected total cost under capacity, compliance, and diversification constraints.
---

# Optimize Carrier Mix

- Formulate the multi-scenario carrier-mix optimization model strictly in `scipy.optimize.milp` with the HiGHS backend (never delegate math to an LLM).
- Minimize expected total cost across all demand scenarios, combining contracted allocations, spot-market overflow, and any minimum commitment shortfalls or fixed commitments.
- Enforce demand satisfaction per lane and scenario, carrier capacity caps, minimum volume commitments, and strict compliance matching (e.g., temperature-controlled, dangerous goods).
- Enforce the maximum single-carrier share constraint to control concentration risk and quantify the cost of diversification.
- Return solver status, optimal lane-carrier allocations, expected and per-scenario costs, binding constraints, and clear diagnostics if the model is infeasible.
