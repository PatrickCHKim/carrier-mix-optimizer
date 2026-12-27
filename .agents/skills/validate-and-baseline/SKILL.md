---
name: validate-and-baseline
description: Run pre-solve feasibility checks on lanes, demand, and carrier compliance, and compute naive 100% spot and single-carrier baselines for benchmarking.
---

# Validate and Baseline

- Run fast pre-solve Python checks in `src/` to catch missing lanes, zero-eligible carriers, or demand exceeding total compliant carrier capacity in any scenario.
- Verify that minimum volume commitments do not exceed carrier capacity caps or conflict with compliance eligibility.
- Compute the **100% spot market** baseline cost across scenarios using lane spot rates and scenario probabilities.
- Compute the **lowest-rate single carrier** baseline per lane (respecting compliance) and flag any capacity or compliance violations it incurs.
- Surface clear infeasibility warnings and baseline summary metrics so every optimizer run can be benchmarked against simple heuristics.
