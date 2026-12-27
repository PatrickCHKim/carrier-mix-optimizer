# European EV Battery Carrier & Contract-Mix Optimizer (ADR Class 9)

> **Live App:** [Launch Streamlit Dashboard (EV Battery Carrier Optimizer)](https://ev-battery-carrier-optimizer.streamlit.app/)

An interactive decision-support tool for European EV battery freight procurement (**ADR 2025 Class 9, UN 3480**). It optimizes weekly Full-Truckload (FTL) carrier contract awards and lane allocations across six gigafactory-to-OEM and reverse-logistics corridors under demand uncertainty, balancing freight spend, spot-market volatility, minimum-volume commitments, and single-carrier concentration risk.

---

## The Supply Chain Problem

Shipping lithium-ion cells, modules, and damaged/defective battery packs across Europe involves hard operational constraints that naive rate-card spreadsheets miss:

- **Strict ADR Class 9 Compliance (UN 3480):** General-freight (`non_adr`) bids must be disqualified regardless of price, while reverse-logistics damaged packs (`MUC-DUI`) require `adr_specialist` (Special Provision 376 / P908) equipment.
- **Demand Uncertainty:** Weekly FTL demand swings across four weighted scenarios (`Low` 15%, `Expected` 55%, `High` 20%, `Disruption_Surge` 10%). Over-committing triggers take-or-pay shortfall penalties in slow weeks; under-contracting forces expensive, capacity-capped spot overflow during surges.
- **Concentration Risk:** Awarding the bulk of volume to one low-cost anchor carrier creates single-point-of-failure exposure. Planners need to see the exact **Cost of Diversification** of capping any single carrier's network share.

---

## Architecture: Deterministic Math in HiGHS, Plain-English Narrative in Gemini

| Layer | Technology | Responsibility |
|---|---|---|
| **Ingestion & Compliance** | `pandas` (`src/ingest.py`) | Strict CSV schema validation, ADR tier normalization, deterministic disqualification of non-compliant bids. |
| **Pre-Solve & Baselines** | `src/baseline.py` | Pre-solve feasibility diagnostics plus 100% Spot and Cheapest Single-Carrier benchmarks with explicit cap-violation tracking. |
| **Optimization Engine** | `scipy.optimize.milp` / **HiGHS** (`src/optimizer.py`) | Two-stage stochastic Mixed-Integer Linear Program (MILP) minimizing expected weekly cost (contract + spot + shortfall) across all 4 scenarios, plus an uncapped-share reference solve to compute exact **Cost of Diversification**. |
| **Executive Trade-Off Memo** | `google-genai` (`src/ai_memo.py`) | Receives **only compact solver KPIs** (never raw CSVs or math tasks) to draft a concise plain-English planner memo via a 3-model fallback chain (`gemini-helium` → `gemini-3.8-flash` → `gemini-3.5-flash-lite`) with **Demo Mode** enabled by default and a 3-run session cap in Live AI Mode. |
| **Scenario Dashboard** | `streamlit` + `plotly` (`app.py`) | Interactive sliders (Demand Surge %, Spot-Rate Spike %, Max Single-Carrier Share %), KPI cards, scenario cost & lane-mix charts, binding constraint diagnostics, and CSV export. |

Keeping all optimization math inside HiGHS guarantees **reproducible, auditable, constraint-verified solutions** with zero LLM hallucination risk, while Gemini translates binding constraints and trade-offs into an executive-ready brief.

---

## Key Benchmark Results (Default Sample Corridors)

Evaluated across 6 European EV corridors (`RTM-SZG`, `WRO-MUC`, `ANR-DAI`, `KOM-STR`, `GOT-BRE`, `MUC-DUI`) at default settings (`0%` Demand Surge, `0%` Spot Spike, `60%` Max Single-Carrier Share):

| Strategy | Expected Weekly Cost | vs. Optimal | Feasibility / Compliance |
|---|---:|---:|---|
| **Optimal Carrier Mix (HiGHS MILP)** | **€155,538.50** | — | **100% Feasible** (0 ADR, capacity, or share breaches) |
| **100% Spot Market Baseline** | €203,148.00 | **Optimal saves 23.4% (€47,609.50/wk)** | 21 spot-cap breaches across scenarios |
| **Cheapest Single-Carrier Baseline** | €154,468.00 | +€1,070.50 (+0.69%) | **Infeasible** — 14 lane, network, and share-cap violations |
| **Uncapped-Share MILP Reference (100% cap)** | €155,438.50 | **€100.00/wk (+0.06%) Cost of Diversification** | Feasible, but concentrates volume beyond the 60% risk cap |

- **Clean Infeasibility Diagnostics:** Stressing the sliders (e.g., `+50%` Demand Surge and `30%` Max Single-Carrier Share) surfaces an actionable banner pinpointing the exact broken lane and scenario—such as `Lane MUC-DUI in scenario 'Disruption_Surge': demand is 15 FTL vs. 14 FTL compliant contract + spot capacity (shortfall of 1 FTL)`—without crashing the app.

---

## Project Structure

```text
carrier-mix-optimizer/
├── app.py                # Streamlit + Plotly interactive scenario dashboard
├── src/
│   ├── ingest.py         # CSV schema validation & ADR Class 9 eligibility filter
│   ├── baseline.py       # Pre-solve checks, 100% Spot & Single-Carrier baselines
│   ├── optimizer.py      # Two-stage stochastic HiGHS MILP & Cost of Diversification
│   └── ai_memo.py        # Demo Mode memo + 3-model Gemini fallback chain
├── data/                 # Sample European EV corridors, carrier rate cards & scenarios
├── SPEC.md               # Domain rules, CSV schemas, and mathematical formulation
└── requirements.txt      # Pinned dependencies for local & Streamlit Cloud deployment
```

---

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app launches in **Demo Mode** (zero API calls). To test **Live AI Mode** locally, set `GEMINI_API_KEY` in your environment or `.streamlit/secrets.toml` (gitignored) and toggle Demo Mode off in the sidebar.
