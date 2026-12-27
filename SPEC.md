# SPEC: European EV Battery Carrier & Contract-Mix Optimizer (ADR Class 9)

## 1. Goal, ADR Class 9 Domain Rules & 5-Skill Data Flow

### Goal
Build a decision-support application in Python (`scipy.optimize.milp` / HiGHS) and Streamlit + Plotly that optimizes weekly Full-Truckload (FTL) carrier contract awards and lane allocations across Europe's EV battery logistics network under demand uncertainty. The optimizer minimizes expected weekly freight cost (contract freight + spot-market overflow + minimum-commitment shortfall penalties) while strictly enforcing ADR 2025 Class 9 compliance, carrier capacity caps, and carrier-concentration limits—and benchmarks every optimal plan against naive heuristics and an uncapped-share reference.

### European EV Battery Corridors (6 Lanes)
| `lane_id` | Corridor | Role in European EV Web | Required ADR Tier |
|---|---|---|---|
| `RTM-SZG` | Rotterdam (NL) → Salzgitter (DE) | Maritime port battery-cell imports to VW PowerCo gigafactory | `adr_standard` |
| `WRO-MUC` | Wrocław (PL) → Munich (DE) | Central-East gigafactory cells/modules to Bavarian OEM assembly | `adr_standard` |
| `ANR-DAI` | Antwerp (BE) → Douai (FR) | Benelux port hub to Northern France EV assembly (ElectriCity) | `adr_standard` |
| `KOM-STR` | Komárom (HU) → Stuttgart (DE) | Central Europe gigafactory modules/packs to Baden-Württemberg OEM | `adr_standard` |
| `GOT-BRE` | Gothenburg (SE) → Bremen (DE) | Nordic port-to-OEM maritime/road EV battery corridor | `adr_standard` |
| `MUC-DUI` | Munich (DE) → Duisburg (DE) | Reverse logistics for damaged/defective packs to recycling/remanufacturing | `adr_specialist` |

### ADR Class 9 Domain Rules (ADR 2025, UN 3480)
All lanes transport lithium-ion EV battery cells, modules, or packs classified under **ADR Class 9, UN 3480**. Carrier eligibility is deterministic across three normalized tiers:
1. **`non_adr` (Disqualified)**: General-freight carriers lacking ADR Class 9 certification. Strictly excluded from all UN 3480 lanes regardless of rate (retained in sample data to verify compliance filtering rejects cheap non-compliant bids).
2. **`adr_standard` (Standard ADR Class 9 — UN 3480)**: ADR-certified drivers, placarded vehicles, fire-suppression kits, and P903/LP903 packaging compliance. Eligible for `adr_standard` forward-logistics lanes only.
3. **`adr_specialist` (Specialist Damaged/Thermal-Monitored ADR)**: ADR 2025 Special Provision 376 and Packing Instructions P908/LP904 equipment (thermal monitoring, containment/venting equipment, damaged/defective transport approval). Eligible for **both** `adr_specialist` reverse-logistics lanes and `adr_standard` lanes.

### Demand Uncertainty Structure (4 Weekly FTL Scenarios)
- **`Low`** (`0.15`): OEM line maintenance or soft EV demand week
- **`Expected`** (`0.55`): Baseline weekly gigafactory-to-OEM production cadence
- **`High`** (`0.20`): Quarter-end build push or ramp-up week
- **`Disruption_Surge`** (`0.10`): Port congestion recovery, recall spike, or gigafactory backlog surge

Scenario probabilities are validated to sum to `1.0`.

### 5-Skill Data Flow
```text
data/lanes.csv, data/carriers.csv, data/scenarios.csv
        │
        ▼
[1. ingest-lanes-and-rates]    src/ingest.py
   Load CSVs, enforce schemas/types, normalize ADR tiers,
   reject bad keys/negatives/inconsistent carrier attrs/bad probabilities
        │
        ▼
[2. validate-and-baseline]     src/baseline.py
   Pre-solve feasibility checks (missing lanes, zero eligible carriers,
   capacity shortfalls, commitment conflicts) + compute:
   • 100% Spot Market baseline
   • Cheapest Single Compliant Carrier per-lane baseline (with breach flags)
        │
        ▼
[3. optimize-mix]              src/optimizer.py
   Solve two-stage stochastic MILP in scipy.optimize.milp (HiGHS):
   • Primary run (with max single-carrier share cap, default 60%)
   • Uncapped-share reference run (100% share) → exact Cost of Diversification
   Return optimal allocations, expected & per-scenario costs, binding constraints
        │
        ▼
[4. explain-tradeoffs]         src/memo.py
   Build compact summary metrics payload (never raw CSVs or LLM math):
   • Demo Mode (default): deterministic executive memo template
   • Live AI Mode (capped): Gemini API 3-model fallback chain
     (gemini-helium → gemini-3.8-flash → gemini-3.5-flash-lite)
        │
        ▼
[5. build-scenario-dashboard]  app.py
   Streamlit + Plotly interactive dashboard:
   3 sliders (Demand Surge %, Spot-Rate Spike %, Max Single-Carrier Share %),
   KPI cards, charts, validation/binding alerts, Demo/Live memo, CSV export
```

---

## 2. Exact CSV Schemas

### `data/lanes.csv`
Primary key: `lane_id` (unique, non-empty).

| Column | Type | Constraints / Allowed Values | Description |
|---|---|---|---|
| `lane_id` | `str` | Unique, non-empty (e.g., `RTM-SZG`) | Corridor identifier |
| `origin` | `str` | Non-empty | Origin city and ISO-2 country (e.g., `Rotterdam (NL)`) |
| `destination` | `str` | Non-empty | Destination city and ISO-2 country (e.g., `Salzgitter (DE)`) |
| `distance_km` | `int` | `> 0` | Corridor distance in km |
| `cargo_type` | `str` | Non-empty (e.g., `ev_cells_new`, `ev_packs_damaged`) | Battery cargo description |
| `un_number` | `str` | Must equal `UN 3480` | ADR dangerous goods classification |
| `required_adr_tier` | `str` | Enum: `adr_standard`, `adr_specialist` | Minimum ADR tier required on this lane |
| `spot_rate_eur_per_ftl` | `float` | `> 0` | Compliant spot-market cost per FTL (EUR) |
| `spot_weekly_cap_ftl` | `int` | `>= 0` | Max compliant spot-market FTLs available per week on this lane |

### `data/carriers.csv`
Primary key: `(carrier_id, lane_id)` (no duplicate lane-carrier pairs). Carrier-level columns (`carrier_name`, `adr_tier`, `network_weekly_cap_ftl`, `min_weekly_commit_ftl`, `shortfall_penalty_eur_per_ftl`) must be identical across all rows of the same `carrier_id`.

| Column | Type | Constraints / Allowed Values | Description |
|---|---|---|---|
| `carrier_id` | `str` | Non-empty (e.g., `CAR-RHEIN-ADR`) | Carrier identifier |
| `carrier_name` | `str` | Non-empty, consistent per `carrier_id` | Display name |
| `adr_tier` | `str` | Enum: `non_adr`, `adr_standard`, `adr_specialist`; consistent per `carrier_id` | Carrier ADR certification tier |
| `lane_id` | `str` | Foreign key to `lanes.csv` | Lane served by this rate-card row |
| `contract_rate_eur_per_ftl` | `float` | `> 0` | Contracted rate per FTL on this lane (EUR) |
| `lane_weekly_cap_ftl` | `int` | `>= 0` | Max weekly FTLs carrier can haul on this specific lane |
| `network_weekly_cap_ftl` | `int` | `>= 0`, consistent per `carrier_id` | Max total weekly FTLs carrier can haul across all lanes |
| `min_weekly_commit_ftl` | `int` | `>= 0`, `<= network_weekly_cap_ftl`, consistent per `carrier_id` | Weekly minimum FTL commitment if carrier is awarded a contract |
| `shortfall_penalty_eur_per_ftl` | `float` | `>= 0`, consistent per `carrier_id` | Take-or-pay / deadfreight penalty per FTL below `min_weekly_commit_ftl` (EUR) |

### `data/scenarios.csv`
Primary key: `(scenario_id, lane_id)` (complete Cartesian coverage of all scenarios × all lanes).

| Column | Type | Constraints / Allowed Values | Description |
|---|---|---|---|
| `scenario_id` | `str` | Enum: `Low`, `Expected`, `High`, `Disruption_Surge` | Demand scenario name |
| `probability` | `float` | `(0, 1]`, consistent per `scenario_id`; unique scenario sum `== 1.0` (±`1e-6`) | Scenario occurrence probability |
| `lane_id` | `str` | Foreign key to `lanes.csv` | Corridor identifier |
| `demand_ftl` | `int` | `>= 0` | Weekly FTL demand for this lane in this scenario |

---

## 3. Mathematical Formulation (Plain English for HiGHS)

All optimization runs strictly in `scipy.optimize.milp` (HiGHS backend) as a **two-stage stochastic Mixed-Integer Linear Program (MILP)**.

### Eligible Pairs & Scenario Adjustments
- **Compliance Filter**: Carrier $c$ is eligible for lane $l$ only if `adr_tier(c)` meets or exceeds `required_adr_tier(l)` (`non_adr` is never eligible; `adr_standard` serves `adr_standard` lanes; `adr_specialist` serves both `adr_standard` and `adr_specialist` lanes). Ineligible pairs are excluded before matrix construction.
- **Interactive Slider Adjustments** (applied transparently before pre-solve checks and HiGHS solve):
  - **Demand Surge (%)** (`-20%` to `+50%`, default `0%`): scales every scenario-lane demand to `max(1, round(demand_ftl * (1 + demand_surge_pct / 100)))` (when base demand > 0).
  - **Spot-Rate Spike (%)** (`0%` to `+80%`, default `0%`): scales every lane's spot rate to `spot_rate_eur_per_ftl * (1 + spot_spike_pct / 100)`.
  - **Max Single-Carrier Share (%)** (`30%` to `100%`, default `60%`): sets the network-wide maximum share parameter `max_share`.

### Decision Variables
1. **Contract Award (`y[c]`, binary: 0 or 1)** — One first-stage decision per compliant carrier $c$: whether carrier $c$ is contracted for the weekly planning horizon.
2. **Contracted FTL Allocation (`x[c, l, s]`, non-negative integer)** — Whole weekly FTLs shipped by contracted carrier $c$ on eligible lane $l$ in scenario $s$.
3. **Spot-Market Overflow (`u[l, s]`, non-negative integer)** — Whole weekly FTLs pushed to compliant spot-market carriers on lane $l$ in scenario $s$.
4. **Commitment Shortfall (`z[c, s]`, non-negative continuous)** — Unused committed FTLs below carrier $c$'s `min_weekly_commit_ftl` in scenario $s$ (only incurred if carrier $c$ is contracted).

### Objective Function
Minimize **Expected Weekly Total Cost (EUR)** across all four scenarios weighted by their probabilities:
- For each scenario $s$, multiply scenario probability $p_s$ by the sum of:
  1. **Contract Freight Cost**: contracted FTLs `x[c, l, s]` × lane contract rate,
  2. **Spot Overflow Cost**: spot FTLs `u[l, s]` × adjusted lane spot rate, and
  3. **Commitment Shortfall Cost**: shortfall FTLs `z[c, s]` × carrier shortfall penalty rate.

### Hard Constraints
1. **Full Demand Satisfaction**: For every lane $l$ and scenario $s$, contracted FTLs across eligible carriers plus spot overflow `u[l, s]` must exactly equal adjusted lane demand $D_{l,s}$.
2. **ADR Compliance Enforcement**: Ineligible carrier-lane pairs (including all `non_adr` rows and `adr_standard` carriers on `adr_specialist` lanes) have zero allocation by construction.
3. **Carrier Lane Capacity Cap**: For every eligible $(c, l)$ and scenario $s$, `x[c, l, s]` cannot exceed `lane_weekly_cap_ftl(c, l) * y[c]` (so uncontracted carriers carry 0 loads).
4. **Carrier Network Capacity Cap**: For every compliant carrier $c$ and scenario $s$, total FTLs hauled across all lanes cannot exceed `network_weekly_cap_ftl(c) * y[c]`.
5. **Spot Market Capacity Cap**: For every lane $l$ and scenario $s$, spot overflow `u[l, s]` cannot exceed `spot_weekly_cap_ftl(l)`.
6. **Minimum Volume Commitment Shortfall Tracking**: For every compliant carrier $c$ and scenario $s$, `z[c, s]` must be at least `min_weekly_commit_ftl(c) * y[c] - sum_l x[c, l, s]` (and $\ge 0$). If a contracted carrier receives fewer loads than its minimum commitment, the gap is charged at its shortfall penalty.
7. **Max Single-Carrier Share Cap (Diversification)**: For every compliant carrier $c$ and scenario $s$, total FTLs allocated to carrier $c$ across all lanes cannot exceed `max_share` × total network FTL demand in scenario $s$.

### Benchmarks & Diversification Cost
- **100% Spot Market Baseline**: Expected weekly cost if all demand $D_{l,s}$ in every scenario moves at adjusted `spot_rate_eur_per_ftl` (flags any lane-scenario where demand exceeds `spot_weekly_cap_ftl`).
- **Cheapest Single Compliant Carrier Baseline**: Per lane, assigns 100% of demand to the single lowest-contract-rate compliant carrier (ignoring capacity and share caps), reporting expected cost alongside every carrier lane-cap, network-cap, and share-cap violation incurred.
- **Unconstrained-Share MILP Reference**: Re-solves the exact same MILP with `max_share = 1.0` (100%). **Cost of Diversification** = `Optimal Expected Cost (at current max_share) − Unconstrained-Share Expected Cost`.

---

## 4. Build Tickets

### Ticket 1: Sample European EV Battery ADR Class 9 CSVs + Ingestion & Validation
- **Files to create**:
  - `data/lanes.csv` (6 European EV battery corridors with realistic distances, UN 3480 requirements, spot rates, and spot caps)
  - `data/carriers.csv` (realistic European carrier mix: 1 `non_adr` low-rate carrier to prove disqualification, 4 `adr_standard` carriers including 1 high-capacity low-cost anchor so the 60% share cap binds meaningfully, and 2 `adr_specialist` carriers serving `MUC-DUI` plus select standard lanes)
  - `data/scenarios.csv` (4 scenarios × 6 lanes = 24 rows, probabilities `0.15 / 0.55 / 0.20 / 0.10`)
  - `src/__init__.py`, `src/ingest.py`
- **Core logic**:
  - Typed CSV loader returning clean structured data (DataFrames + normalized dataclasses/dicts).
  - Strict validation: schema columns, numeric ranges, normalized `adr_tier` enums, unique keys (`lane_id`, `(carrier_id, lane_id)`, `(scenario_id, lane_id)`), consistent carrier-level fields across rows, valid foreign keys, scenario probabilities summing to `1.0`.
  - Deterministic ADR eligibility helper (`is_carrier_eligible(carrier_tier, required_tier)`).
- **Verification**:
  - `python3 -m py_compile src/ingest.py`
  - Run CLI/validation check on `data/` confirming zero schema errors, `non_adr` carrier filtered out, and `adr_specialist` exclusively eligible for `MUC-DUI`.

### Ticket 2: Pre-Solve Checks, Naive Baselines & Multi-Scenario HiGHS Optimizer
- **Files to create**:
  - `src/baseline.py`
  - `src/optimizer.py`
- **Core logic**:
  - `src/baseline.py`: fast pre-solve feasibility diagnostics (missing lanes, zero eligible carriers, scenario demand exceeding total compliant contract + spot capacity, commitment vs. capacity conflicts, share-cap infeasibility) + **100% Spot Market** baseline + **Cheapest Single Compliant Carrier per lane** baseline with explicit breach reporting.
  - `src/optimizer.py`: exact HiGHS MILP (`scipy.optimize.milp`) implementing Section 3, returning solver status, optimal contract awards, per-scenario and expected allocations, cost breakdown (contract / spot / shortfall), binding constraints (tight lane caps, network caps, spot caps, share caps, commitment shortfalls), infeasibility diagnostics, and automatic **Unconstrained-Share MILP** run to compute **Cost of Diversification**.
- **Verification**:
  - `python3 -m py_compile src/baseline.py src/optimizer.py`
  - Run verification script on `data/` asserting: demand satisfied with zero residual, zero `non_adr` volume, zero `adr_standard` volume on `MUC-DUI`, all capacity & share caps respected, optimal expected cost < 100% Spot baseline, Cost of Diversification $\ge 0$, and clear infeasibility warning when extreme stress sliders are tested.

### Ticket 3: Gemini Executive Trade-Off Memo (Demo Mode + 3-Model Live Fallback)
- **Files to create**:
  - `src/memo.py`
- **Core logic**:
  - Compact summary payload builder extracting only solver KPIs (optimal vs. 100% Spot & Single-Carrier savings, Cost of Diversification, scenario cost spread, top binding constraints, compliance/breach highlights)—never raw CSV rows or math delegation.
  - **Demo Mode (default)**: deterministic, plain-English executive memo template populated directly from solver metrics (zero API calls).
  - **Live AI Mode**: calls Google Gemini API via the 3-model fallback chain:
    1. `gemini-helium`
    2. `gemini-3.8-flash`
    3. `gemini-3.5-flash-lite`
  - Reads API key exclusively from `GEMINI_API_KEY` environment variable or Streamlit `st.secrets`; never hardcoded. Returns active model name, fallback trace (if any), and graceful fallback to Demo Mode on missing key/quota error.
- **Verification**:
  - `python3 -m py_compile src/memo.py`
  - Verify Demo Mode memo generation on live HiGHS output and confirm fallback/missing-key handling without errors or hardcoded secrets.

### Ticket 4: Interactive Streamlit + Plotly Dashboard & Deployment Pinning
- **Files to create**:
  - `app.py`
  - `requirements.txt` (pinned versions for `streamlit`, `scipy`, `pandas`, `numpy`, `plotly`, `google-genai`)
  - `.gitignore` (ensuring `.streamlit/secrets.toml` and `.env` are never committed)
- **Core logic**:
  - Sidebar controls: **Demand Surge (%)**, **Spot-Rate Spike (%)**, **Max Single-Carrier Share (%)**, plus **Demo Mode (default) / Live AI Mode** toggle with visible per-session AI call counter and hard cap (3 calls/session).
  - Main dashboard:
    - Pre-solve validation & infeasibility alert banner (dynamically reacts to slider stress).
    - Headline KPI strip: Expected Weekly Cost (€), Savings vs. 100% Spot (€ / %), Savings vs. Single-Carrier (€ / % + breach count), Cost of Diversification (€ / %).
    - Plotly charts: (1) Expected & Per-Scenario Cost Comparison (Optimal vs. 100% Spot vs. Single-Carrier vs. Uncapped), (2) Lane-by-Carrier Contract vs. Spot Mix, (3) Carrier Network Utilization & Share Cap Diagnostics.
    - Binding constraints & baseline breach callout panel.
    - Executive Trade-Off Memo section (Demo Mode instant render; Live AI Mode button gated by session cap).
    - Downloadable CSV export of optimal lane-by-carrier allocations across scenarios.
- **Verification**:
  - `python3 -m py_compile app.py`
  - Run headless import/smoke verification across full pipeline (`ingest` → `baseline` → `optimizer` → `memo`) and verify `requirements.txt` pinned versions and `.gitignore` secret protection.
