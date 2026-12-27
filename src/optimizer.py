"""Two-stage stochastic MILP carrier-mix optimizer using scipy.optimize.milp (HiGHS)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from src.baseline import (
    FeasibilityReport,
    SingleCarrierBaselineResult,
    SpotBaselineResult,
    compute_single_carrier_baseline,
    compute_spot_baseline,
    run_pre_solve_checks,
)
from src.ingest import (
    Dataset,
    DataValidationError,
    VALID_SCENARIOS,
    apply_scenario_adjustments,
    load_dataset,
)


@dataclass(frozen=True)
class BindingConstraint:
    """Represents a tight (binding) constraint or active commitment shortfall in the optimal plan."""

    constraint_type: str  # "lane_cap" | "network_cap" | "spot_cap" | "share_cap" | "shortfall"
    scenario_id: str
    entity: str
    used: float
    limit: float
    message: str


@dataclass
class OptimizationResult:
    """Structured output of the HiGHS two-stage stochastic MILP."""

    success: bool
    status: int
    status_message: str
    solve_time_sec: float
    max_share: float
    expected_cost_eur: float | None = None
    expected_cost_breakdown: dict[str, float] = field(default_factory=dict)
    scenario_costs: dict[str, dict[str, float]] = field(default_factory=dict)
    contracted_carriers: list[str] = field(default_factory=list)
    allocations_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    carrier_summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    binding_constraints: list[BindingConstraint] = field(default_factory=list)
    infeasibility_diagnostics: list[str] = field(default_factory=list)
    unconstrained_expected_cost_eur: float | None = None
    cost_of_diversification_eur: float | None = None
    cost_of_diversification_pct: float | None = None


@dataclass
class AnalysisBundle:
    """Complete end-to-end result bundle for a scenario configuration."""

    dataset: Dataset
    feasibility: FeasibilityReport
    spot_baseline: SpotBaselineResult
    single_carrier_baseline: SingleCarrierBaselineResult
    optimization: OptimizationResult


def _solve_milp_core(
    dataset: Dataset,
    max_share: float,
    time_limit_sec: float,
    scenario_subset: tuple[str, ...] = VALID_SCENARIOS,
) -> tuple[object, dict]:
    """Build and solve the HiGHS MILP for the given dataset and scenario_subset."""
    lanes = dataset.lanes_df["lane_id"].astype(str).tolist()
    scenarios = list(scenario_subset)
    eligible_pairs = list(dataset.eligible_pairs)
    compliant_carriers = sorted({c for c, _ in eligible_pairs})

    # Fast lookup maps
    rate_map: dict[tuple[str, str], float] = {}
    lane_cap_map: dict[tuple[str, str], int] = {}
    eligible_set = set(eligible_pairs)
    for row in dataset.carriers_df.itertuples(index=False):
        pair = (str(row.carrier_id), str(row.lane_id))
        if pair in eligible_set:
            rate_map[pair] = float(row.contract_rate_eur_per_ftl)
            lane_cap_map[pair] = int(row.lane_weekly_cap_ftl)

    spot_rate_map = dict(
        zip(dataset.lanes_df["lane_id"].astype(str), dataset.lanes_df["spot_rate_eur_per_ftl"].astype(float))
    )
    spot_cap_map = dict(
        zip(dataset.lanes_df["lane_id"].astype(str), dataset.lanes_df["spot_weekly_cap_ftl"].astype(int))
    )
    demand_map: dict[tuple[str, str], int] = {}
    for row in dataset.scenarios_df.itertuples(index=False):
        demand_map[(str(row.scenario_id), str(row.lane_id))] = int(row.demand_ftl)

    scenario_total_demand = {
        s: sum(demand_map[(s, l)] for l in lanes) for s in scenarios
    }
    eligible_lanes_by_carrier: dict[str, list[str]] = {c: [] for c in compliant_carriers}
    eligible_carriers_by_lane: dict[str, list[str]] = {l: [] for l in lanes}
    for c, l in eligible_pairs:
        eligible_lanes_by_carrier[c].append(l)
        eligible_carriers_by_lane[l].append(c)

    # Variable indexing:
    # 1. y[c]          binary (0..1)
    # 2. x[c, l, s]    integer >= 0
    # 3. u[l, s]       integer 0..spot_cap[l]
    # 4. z[c, s]       continuous >= 0
    y_idx: dict[str, int] = {}
    x_idx: dict[tuple[str, str, str], int] = {}
    u_idx: dict[tuple[str, str], int] = {}
    z_idx: dict[tuple[str, str], int] = {}

    cursor = 0
    for c in compliant_carriers:
        y_idx[c] = cursor
        cursor += 1
    for s in scenarios:
        for c, l in eligible_pairs:
            x_idx[(c, l, s)] = cursor
            cursor += 1
    for s in scenarios:
        for l in lanes:
            u_idx[(l, s)] = cursor
            cursor += 1
    for s in scenarios:
        for c in compliant_carriers:
            z_idx[(c, s)] = cursor
            cursor += 1

    n_vars = cursor
    c_obj = np.zeros(n_vars, dtype=float)
    integrality = np.zeros(n_vars, dtype=int)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)

    for c, idx in y_idx.items():
        integrality[idx] = 1
        ub[idx] = 1.0

    for (c, l, s), idx in x_idx.items():
        integrality[idx] = 1
        c_obj[idx] = dataset.scenario_probs[s] * rate_map[(c, l)]
        ub[idx] = float(lane_cap_map[(c, l)])

    for (l, s), idx in u_idx.items():
        integrality[idx] = 1
        c_obj[idx] = dataset.scenario_probs[s] * spot_rate_map[l]
        ub[idx] = float(spot_cap_map[l])

    for (c, s), idx in z_idx.items():
        integrality[idx] = 0
        c_obj[idx] = dataset.scenario_probs[s] * dataset.carrier_profiles[c].shortfall_penalty_eur_per_ftl

    # Assemble sparse constraint matrix in COO lists
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    con_lb: list[float] = []
    con_ub: list[float] = []
    row_id = 0

    def add_row(entries: list[tuple[int, float]], lower: float, upper: float) -> None:
        nonlocal row_id
        for col, val in entries:
            rows.append(row_id)
            cols.append(col)
            vals.append(val)
        con_lb.append(lower)
        con_ub.append(upper)
        row_id += 1

    # Constraint 1: Full Demand Satisfaction: sum_c x[c,l,s] + u[l,s] == D[l,s]
    for s in scenarios:
        for l in lanes:
            entries = [(x_idx[(c, l, s)], 1.0) for c in eligible_carriers_by_lane[l]]
            entries.append((u_idx[(l, s)], 1.0))
            d = float(demand_map[(s, l)])
            add_row(entries, d, d)

    # Constraint 2: ADR Compliance is enforced by construction (ineligible pairs excluded).

    # Constraint 3: Carrier Lane Capacity Cap: x[c,l,s] - lane_cap[c,l] * y[c] <= 0
    for s in scenarios:
        for c, l in eligible_pairs:
            cap = float(lane_cap_map[(c, l)])
            add_row([(x_idx[(c, l, s)], 1.0), (y_idx[c], -cap)], -np.inf, 0.0)

    # Constraint 4: Carrier Network Capacity Cap: sum_l x[c,l,s] - net_cap[c] * y[c] <= 0
    for s in scenarios:
        for c in compliant_carriers:
            net_cap = float(dataset.carrier_profiles[c].network_weekly_cap_ftl)
            entries = [(x_idx[(c, l, s)], 1.0) for l in eligible_lanes_by_carrier[c]]
            entries.append((y_idx[c], -net_cap))
            add_row(entries, -np.inf, 0.0)

    # Constraint 5: Spot Market Capacity Cap is enforced via variable upper bounds u[l,s] <= spot_cap[l].

    # Constraint 6: Minimum Volume Commitment Shortfall:
    # min_commit[c] * y[c] - sum_l x[c,l,s] - z[c,s] <= 0
    for s in scenarios:
        for c in compliant_carriers:
            min_commit = float(dataset.carrier_profiles[c].min_weekly_commit_ftl)
            if min_commit > 0.0:
                entries = [(y_idx[c], min_commit), (z_idx[(c, s)], -1.0)]
                for l in eligible_lanes_by_carrier[c]:
                    entries.append((x_idx[(c, l, s)], -1.0))
                add_row(entries, -np.inf, 0.0)

    # Constraint 7: Max Single-Carrier Share Cap:
    # sum_l x[c,l,s] <= max_share * D_total[s]
    for s in scenarios:
        share_cap_ftl = max_share * float(scenario_total_demand[s])
        for c in compliant_carriers:
            entries = [(x_idx[(c, l, s)], 1.0) for l in eligible_lanes_by_carrier[c]]
            if entries:
                add_row(entries, -np.inf, share_cap_ftl)

    a_mat = csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    constraints = LinearConstraint(a_mat, np.array(con_lb, dtype=float), np.array(con_ub, dtype=float))
    bounds = Bounds(lb, ub)

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(time_limit_sec)},
    )

    meta = {
        "lanes": lanes,
        "scenarios": scenarios,
        "compliant_carriers": compliant_carriers,
        "eligible_pairs": eligible_pairs,
        "eligible_lanes_by_carrier": eligible_lanes_by_carrier,
        "rate_map": rate_map,
        "lane_cap_map": lane_cap_map,
        "spot_rate_map": spot_rate_map,
        "spot_cap_map": spot_cap_map,
        "demand_map": demand_map,
        "scenario_total_demand": scenario_total_demand,
        "y_idx": y_idx,
        "x_idx": x_idx,
        "u_idx": u_idx,
        "z_idx": z_idx,
    }
    return res, meta


def _diagnose_infeasibility(
    dataset: Dataset, max_share: float, time_limit_sec: float
) -> list[str]:
    """Produce structured plain-English diagnostics explaining why the MILP is infeasible."""
    diagnostics: list[str] = []

    pre_check = run_pre_solve_checks(dataset, max_share=max_share)
    for err in pre_check.errors:
        diagnostics.append(err.message)

    # Probe unconstrained share (100%) to see if max_share alone caused infeasibility
    if max_share < 1.0:
        unconstrained_res, _ = _solve_milp_core(
            dataset, max_share=1.0, time_limit_sec=min(5.0, time_limit_sec)
        )
        if unconstrained_res.status == 0:
            # Find which specific scenario(s) fail under max_share
            failing_scenarios: list[str] = []
            for sid in VALID_SCENARIOS:
                s_res, _ = _solve_milp_core(
                    dataset,
                    max_share=max_share,
                    time_limit_sec=min(2.0, time_limit_sec),
                    scenario_subset=(sid,),
                )
                if s_res.status == 2:
                    failing_scenarios.append(sid)
            scen_str = ", ".join(failing_scenarios) if failing_scenarios else "the combined horizon"
            msg = (
                f"Share-cap infeasibility: the network is feasible at 100% max carrier share, "
                f"but enforcing max_share={max_share:.0%} makes {scen_str} infeasible because "
                f"compliant carrier caps and spot capacity cannot cover lane demand under the "
                f"{max_share:.0%} concentration limit."
            )
            if msg not in diagnostics:
                diagnostics.append(msg)

    # If still no specific diagnostic, probe per-scenario to isolate which scenario failed
    if not diagnostics:
        failing_scenarios = []
        for sid in VALID_SCENARIOS:
            s_res, _ = _solve_milp_core(
                dataset,
                max_share=max_share,
                time_limit_sec=min(2.0, time_limit_sec),
                scenario_subset=(sid,),
            )
            if s_res.status == 2:
                failing_scenarios.append(sid)
        if failing_scenarios:
            diagnostics.append(
                f"Infeasible in scenario(s): {', '.join(failing_scenarios)} under current "
                f"demand surge ({dataset.demand_surge_pct:+.0f}%) and max share ({max_share:.0%})."
            )
        else:
            diagnostics.append(
                "No feasible carrier-mix satisfies all demand, ADR compliance, capacity, and "
                f"share-cap ({max_share:.0%}) constraints simultaneously."
            )

    return diagnostics


def solve_carrier_mix(
    dataset: Dataset,
    max_share: float = 0.60,
    time_limit_sec: float = 10.0,
    compute_unconstrained_reference: bool = True,
) -> OptimizationResult:
    """Solve the two-stage stochastic carrier-mix MILP using HiGHS.

    Optionally also solves the unconstrained-share (max_share=1.0) reference MILP
    to quantify exact Cost of Diversification.
    """
    if not (0.0 < max_share <= 1.0):
        raise DataValidationError(f"max_share must be in (0.0, 1.0], got {max_share}.")
    if time_limit_sec <= 0.0:
        raise DataValidationError(f"time_limit_sec must be > 0, got {time_limit_sec}.")

    t0 = time.perf_counter()
    res, meta = _solve_milp_core(dataset, max_share=max_share, time_limit_sec=time_limit_sec)
    solve_time = time.perf_counter() - t0

    status = int(res.status)
    status_msg = str(res.message)

    if status == 2:
        diagnostics = _diagnose_infeasibility(dataset, max_share=max_share, time_limit_sec=time_limit_sec)
        return OptimizationResult(
            success=False,
            status=status,
            status_message=f"Infeasible (HiGHS status 2): {status_msg}",
            solve_time_sec=round(solve_time, 4),
            max_share=float(max_share),
            infeasibility_diagnostics=diagnostics,
        )

    if status != 0 or res.x is None:
        return OptimizationResult(
            success=False,
            status=status,
            status_message=f"Solver did not reach optimality (HiGHS status {status}): {status_msg}",
            solve_time_sec=round(solve_time, 4),
            max_share=float(max_share),
            infeasibility_diagnostics=[
                f"HiGHS terminated with status {status} ({status_msg}) within time_limit={time_limit_sec}s."
            ],
        )

    sol = res.x
    lanes: list[str] = meta["lanes"]
    scenarios: list[str] = meta["scenarios"]
    compliant_carriers: list[str] = meta["compliant_carriers"]
    eligible_pairs: list[tuple[str, str]] = meta["eligible_pairs"]
    eligible_lanes_by_carrier: dict[str, list[str]] = meta["eligible_lanes_by_carrier"]
    rate_map: dict[tuple[str, str], float] = meta["rate_map"]
    lane_cap_map: dict[tuple[str, str], int] = meta["lane_cap_map"]
    spot_rate_map: dict[str, float] = meta["spot_rate_map"]
    spot_cap_map: dict[str, int] = meta["spot_cap_map"]
    scenario_total_demand: dict[str, int] = meta["scenario_total_demand"]
    y_idx: dict[str, int] = meta["y_idx"]
    x_idx: dict[tuple[str, str, str], int] = meta["x_idx"]
    u_idx: dict[tuple[str, str], int] = meta["u_idx"]
    z_idx: dict[tuple[str, str], int] = meta["z_idx"]

    y_val = {c: int(round(sol[y_idx[c]])) for c in compliant_carriers}
    contracted_carriers = [c for c in compliant_carriers if y_val[c] == 1]

    alloc_rows: list[dict] = []
    scenario_costs: dict[str, dict[str, float]] = {}
    binding_constraints: list[BindingConstraint] = []

    exp_contract = 0.0
    exp_spot = 0.0
    exp_shortfall = 0.0

    # Per-carrier tracking across scenarios
    carrier_exp_ftl: dict[str, float] = {c: 0.0 for c in compliant_carriers}
    carrier_exp_shortfall_ftl: dict[str, float] = {c: 0.0 for c in compliant_carriers}
    carrier_exp_shortfall_eur: dict[str, float] = {c: 0.0 for c in compliant_carriers}
    carrier_max_share: dict[str, float] = {c: 0.0 for c in compliant_carriers}
    carrier_max_util: dict[str, float] = {c: 0.0 for c in compliant_carriers}

    for s in scenarios:
        prob = dataset.scenario_probs[s]
        s_contract_eur = 0.0
        s_spot_eur = 0.0
        s_shortfall_eur = 0.0
        s_spot_ftl = 0
        s_total_demand = scenario_total_demand[s]
        share_limit_ftl = math.floor(max_share * s_total_demand + 1e-9)

        # Contract allocations
        for c, l in eligible_pairs:
            ftl = int(round(sol[x_idx[(c, l, s)]]))
            if ftl > 0:
                rate = rate_map[(c, l)]
                cost = ftl * rate
                s_contract_eur += cost
                prof = dataset.carrier_profiles[c]
                alloc_rows.append(
                    {
                        "scenario_id": s,
                        "probability": prob,
                        "lane_id": l,
                        "carrier_id": c,
                        "carrier_name": prof.carrier_name,
                        "adr_tier": prof.adr_tier,
                        "source": "contract",
                        "ftl": ftl,
                        "rate_eur_per_ftl": rate,
                        "cost_eur": round(cost, 2),
                    }
                )
            lane_cap = lane_cap_map[(c, l)]
            if y_val[c] == 1 and lane_cap > 0 and ftl >= lane_cap:
                binding_constraints.append(
                    BindingConstraint(
                        constraint_type="lane_cap",
                        scenario_id=s,
                        entity=f"{c} on {l}",
                        used=float(ftl),
                        limit=float(lane_cap),
                        message=f"[{s}] Lane cap binding: {c} at {ftl}/{lane_cap} FTL on {l}.",
                    )
                )

        # Spot allocations
        for l in lanes:
            u_ftl = int(round(sol[u_idx[(l, s)]]))
            if u_ftl > 0:
                rate = spot_rate_map[l]
                cost = u_ftl * rate
                s_spot_eur += cost
                s_spot_ftl += u_ftl
                alloc_rows.append(
                    {
                        "scenario_id": s,
                        "probability": prob,
                        "lane_id": l,
                        "carrier_id": "SPOT_MARKET",
                        "carrier_name": "Compliant Spot Market",
                        "adr_tier": "spot_compliant",
                        "source": "spot",
                        "ftl": u_ftl,
                        "rate_eur_per_ftl": rate,
                        "cost_eur": round(cost, 2),
                    }
                )
            spot_cap = spot_cap_map[l]
            if spot_cap > 0 and u_ftl >= spot_cap:
                binding_constraints.append(
                    BindingConstraint(
                        constraint_type="spot_cap",
                        scenario_id=s,
                        entity=l,
                        used=float(u_ftl),
                        limit=float(spot_cap),
                        message=f"[{s}] Spot cap binding on {l}: {u_ftl}/{spot_cap} FTL.",
                    )
                )

        # Carrier network caps, share caps, and commitment shortfalls
        for c in compliant_carriers:
            prof = dataset.carrier_profiles[c]
            c_ftl = sum(int(round(sol[x_idx[(c, l, s)]])) for l in eligible_lanes_by_carrier[c])
            z_ftl = max(0.0, float(sol[z_idx[(c, s)]]))
            if z_ftl < 1e-6:
                z_ftl = 0.0
            c_shortfall_eur = z_ftl * prof.shortfall_penalty_eur_per_ftl
            s_shortfall_eur += c_shortfall_eur

            carrier_exp_ftl[c] += prob * c_ftl
            carrier_exp_shortfall_ftl[c] += prob * z_ftl
            carrier_exp_shortfall_eur[c] += prob * c_shortfall_eur

            if s_total_demand > 0:
                carrier_max_share[c] = max(carrier_max_share[c], c_ftl / s_total_demand)
            if prof.network_weekly_cap_ftl > 0:
                carrier_max_util[c] = max(carrier_max_util[c], c_ftl / prof.network_weekly_cap_ftl)

            if y_val[c] == 1 and prof.network_weekly_cap_ftl > 0 and c_ftl >= prof.network_weekly_cap_ftl:
                binding_constraints.append(
                    BindingConstraint(
                        constraint_type="network_cap",
                        scenario_id=s,
                        entity=c,
                        used=float(c_ftl),
                        limit=float(prof.network_weekly_cap_ftl),
                        message=(
                            f"[{s}] Network cap binding: {c} at "
                            f"{c_ftl}/{prof.network_weekly_cap_ftl} FTL."
                        ),
                    )
                )

            if max_share < 1.0 and s_total_demand > 0 and c_ftl >= share_limit_ftl and share_limit_ftl > 0:
                binding_constraints.append(
                    BindingConstraint(
                        constraint_type="share_cap",
                        scenario_id=s,
                        entity=c,
                        used=float(c_ftl),
                        limit=float(share_limit_ftl),
                        message=(
                            f"[{s}] Share cap ({max_share:.0%}) binding: {c} at "
                            f"{c_ftl}/{s_total_demand} FTL ({c_ftl / s_total_demand:.1%})."
                        ),
                    )
                )

            if z_ftl > 1e-4:
                binding_constraints.append(
                    BindingConstraint(
                        constraint_type="shortfall",
                        scenario_id=s,
                        entity=c,
                        used=float(c_ftl),
                        limit=float(prof.min_weekly_commit_ftl),
                        message=(
                            f"[{s}] Commitment shortfall: {c} hauled {c_ftl} FTL vs "
                            f"{prof.min_weekly_commit_ftl} FTL min commit "
                            f"(penalty €{c_shortfall_eur:,.2f})."
                        ),
                    )
                )

        s_total_eur = s_contract_eur + s_spot_eur + s_shortfall_eur
        scenario_costs[s] = {
            "total_eur": round(s_total_eur, 2),
            "contract_eur": round(s_contract_eur, 2),
            "spot_eur": round(s_spot_eur, 2),
            "shortfall_eur": round(s_shortfall_eur, 2),
            "total_ftl": float(s_total_demand),
            "spot_ftl": float(s_spot_ftl),
        }
        exp_contract += prob * s_contract_eur
        exp_spot += prob * s_spot_eur
        exp_shortfall += prob * s_shortfall_eur

    expected_total = exp_contract + exp_spot + exp_shortfall
    allocations_df = pd.DataFrame(alloc_rows)

    carrier_summary_rows = []
    for c in compliant_carriers:
        prof = dataset.carrier_profiles[c]
        carrier_summary_rows.append(
            {
                "carrier_id": c,
                "carrier_name": prof.carrier_name,
                "adr_tier": prof.adr_tier,
                "contracted": bool(y_val[c]),
                "network_weekly_cap_ftl": prof.network_weekly_cap_ftl,
                "min_weekly_commit_ftl": prof.min_weekly_commit_ftl,
                "expected_ftl": round(carrier_exp_ftl[c], 2),
                "max_scenario_share_pct": round(carrier_max_share[c] * 100.0, 2),
                "max_network_util_pct": round(carrier_max_util[c] * 100.0, 2),
                "expected_shortfall_ftl": round(carrier_exp_shortfall_ftl[c], 2),
                "expected_shortfall_eur": round(carrier_exp_shortfall_eur[c], 2),
            }
        )
    carrier_summary_df = pd.DataFrame(carrier_summary_rows)

    # Unconstrained-Share MILP reference for Cost of Diversification
    unconstrained_cost: float | None = None
    cost_of_div_eur: float | None = None
    cost_of_div_pct: float | None = None

    if compute_unconstrained_reference:
        if math.isclose(max_share, 1.0, abs_tol=1e-9):
            unconstrained_cost = round(expected_total, 2)
            cost_of_div_eur = 0.0
            cost_of_div_pct = 0.0
        else:
            ref_res = solve_carrier_mix(
                dataset,
                max_share=1.0,
                time_limit_sec=time_limit_sec,
                compute_unconstrained_reference=False,
            )
            if ref_res.success and ref_res.expected_cost_eur is not None:
                unconstrained_cost = ref_res.expected_cost_eur
                diff = expected_total - unconstrained_cost
                cost_of_div_eur = round(max(0.0, diff), 2)
                cost_of_div_pct = (
                    round((cost_of_div_eur / unconstrained_cost) * 100.0, 2)
                    if unconstrained_cost > 0
                    else 0.0
                )

    return OptimizationResult(
        success=True,
        status=status,
        status_message=status_msg,
        solve_time_sec=round(solve_time, 4),
        max_share=float(max_share),
        expected_cost_eur=round(expected_total, 2),
        expected_cost_breakdown={
            "total_eur": round(expected_total, 2),
            "contract_eur": round(exp_contract, 2),
            "spot_eur": round(exp_spot, 2),
            "shortfall_eur": round(exp_shortfall, 2),
        },
        scenario_costs=scenario_costs,
        contracted_carriers=contracted_carriers,
        allocations_df=allocations_df,
        carrier_summary_df=carrier_summary_df,
        binding_constraints=binding_constraints,
        infeasibility_diagnostics=[],
        unconstrained_expected_cost_eur=unconstrained_cost,
        cost_of_diversification_eur=cost_of_div_eur,
        cost_of_diversification_pct=cost_of_div_pct,
    )


def run_full_analysis(
    data_dir: str | Path = "data",
    demand_surge_pct: float = 0.0,
    spot_spike_pct: float = 0.0,
    max_share: float = 0.60,
    time_limit_sec: float = 10.0,
) -> AnalysisBundle:
    """Load data, apply slider adjustments, run pre-solve checks, compute baselines, and solve MILP."""
    base_ds = load_dataset(data_dir)
    adj_ds = apply_scenario_adjustments(
        base_ds,
        demand_surge_pct=demand_surge_pct,
        spot_spike_pct=spot_spike_pct,
    )
    feasibility = run_pre_solve_checks(adj_ds, max_share=max_share)
    spot_baseline = compute_spot_baseline(adj_ds)
    single_carrier_baseline = compute_single_carrier_baseline(adj_ds, max_share=max_share)
    optimization = solve_carrier_mix(
        adj_ds,
        max_share=max_share,
        time_limit_sec=time_limit_sec,
        compute_unconstrained_reference=True,
    )
    return AnalysisBundle(
        dataset=adj_ds,
        feasibility=feasibility,
        spot_baseline=spot_baseline,
        single_carrier_baseline=single_carrier_baseline,
        optimization=optimization,
    )
