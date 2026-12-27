"""Pre-solve feasibility diagnostics and naive heuristic baselines (100% Spot & Single-Carrier)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.ingest import Dataset, DataValidationError, VALID_SCENARIOS


@dataclass(frozen=True)
class FeasibilityIssue:
    """Structured pre-solve feasibility error or warning."""

    severity: str  # "error" | "warning"
    code: str
    message: str
    lane_id: str | None = None
    scenario_id: str | None = None
    carrier_id: str | None = None


@dataclass
class FeasibilityReport:
    """Aggregated pre-solve feasibility diagnostics."""

    is_feasible: bool
    errors: list[FeasibilityIssue] = field(default_factory=list)
    warnings: list[FeasibilityIssue] = field(default_factory=list)
    summary_messages: list[str] = field(default_factory=list)


@dataclass
class SpotBaselineResult:
    """100% Spot Market baseline benchmark."""

    expected_cost_eur: float
    scenario_costs_eur: dict[str, float]
    spot_cap_breaches: list[dict[str, Any]]
    breach_count: int


@dataclass
class SingleCarrierBaselineResult:
    """Cheapest single compliant carrier per-lane heuristic benchmark."""

    expected_cost_eur: float
    scenario_costs_eur: dict[str, float]
    lane_assignments: dict[str, str]
    violations: list[dict[str, Any]]
    violation_count: int
    violation_counts_by_type: dict[str, int]


def _validate_max_share(max_share: float) -> float:
    if not (0.0 < max_share <= 1.0):
        raise DataValidationError(
            f"max_share must be in (0.0, 1.0], got {max_share}."
        )
    return float(max_share)


def run_pre_solve_checks(dataset: Dataset, max_share: float = 0.60) -> FeasibilityReport:
    """Run fast deterministic pre-solve checks on lanes, compliance, capacity, commitments, and share cap."""
    max_share = _validate_max_share(max_share)
    errors: list[FeasibilityIssue] = []
    warnings: list[FeasibilityIssue] = []

    lanes_df = dataset.lanes_df
    carriers_df = dataset.carriers_df
    scenarios_df = dataset.scenarios_df
    eligible_set = set(dataset.eligible_pairs)

    lane_spot_cap = dict(zip(lanes_df["lane_id"], lanes_df["spot_weekly_cap_ftl"]))
    lane_req_tier = dict(zip(lanes_df["lane_id"], lanes_df["required_adr_tier"]))

    eligible_carriers_df = carriers_df[
        carriers_df.apply(lambda r: (r["carrier_id"], r["lane_id"]) in eligible_set, axis=1)
    ]

    # 1. Check for lanes with zero compliant carriers
    eligible_by_lane: dict[str, list[tuple[str, int]]] = {
        str(lid): [] for lid in lanes_df["lane_id"]
    }
    eligible_lane_cap_by_carrier: dict[str, int] = {}
    for row in eligible_carriers_df.itertuples(index=False):
        cid = str(row.carrier_id)
        lid = str(row.lane_id)
        cap = int(row.lane_weekly_cap_ftl)
        eligible_by_lane[lid].append((cid, cap))
        eligible_lane_cap_by_carrier[cid] = eligible_lane_cap_by_carrier.get(cid, 0) + cap

    for lid, carrier_caps in eligible_by_lane.items():
        if not carrier_caps:
            spot_cap = int(lane_spot_cap[lid])
            max_demand = int(
                scenarios_df.loc[scenarios_df["lane_id"] == lid, "demand_ftl"].max()
            )
            if spot_cap < max_demand:
                errors.append(
                    FeasibilityIssue(
                        severity="error",
                        code="NO_COMPLIANT_CARRIER",
                        lane_id=lid,
                        message=(
                            f"Lane {lid} (requires {lane_req_tier[lid]}) has zero compliant "
                            f"carriers and spot cap ({spot_cap} FTL) is below peak demand ({max_demand} FTL)."
                        ),
                    )
                )
            else:
                warnings.append(
                    FeasibilityIssue(
                        severity="warning",
                        code="NO_COMPLIANT_CARRIER_SPOT_ONLY",
                        lane_id=lid,
                        message=(
                            f"Lane {lid} (requires {lane_req_tier[lid]}) has zero compliant "
                            f"contract carriers; 100% of demand must move on spot."
                        ),
                    )
                )

    # 2. Check per-lane, per-scenario total compliant contract + spot capacity vs demand
    for row in scenarios_df.itertuples(index=False):
        sid = str(row.scenario_id)
        lid = str(row.lane_id)
        demand = int(row.demand_ftl)
        contract_cap = sum(cap for _, cap in eligible_by_lane[lid])
        spot_cap = int(lane_spot_cap[lid])
        total_cap = contract_cap + spot_cap
        if total_cap < demand:
            deficit = demand - total_cap
            errors.append(
                FeasibilityIssue(
                    severity="error",
                    code="LANE_CAPACITY_SHORTFALL",
                    lane_id=lid,
                    scenario_id=sid,
                    message=(
                        f"Lane {lid} in scenario '{sid}': demand is {demand} FTL, but total "
                        f"compliant contract cap ({contract_cap} FTL) + spot cap ({spot_cap} FTL) "
                        f"= {total_cap} FTL (shortfall of {deficit} FTL)."
                    ),
                )
            )

    # 3. Check network-wide scenario capacity with and without max_share cap
    compliant_carrier_ids = sorted(eligible_lane_cap_by_carrier.keys())
    for sid in VALID_SCENARIOS:
        s_rows = scenarios_df.loc[scenarios_df["scenario_id"] == sid]
        total_demand = int(s_rows["demand_ftl"].sum())
        usable_spot = sum(
            min(int(lane_spot_cap[str(r.lane_id)]), int(r.demand_ftl))
            for r in s_rows.itertuples(index=False)
        )

        # Uncapped network contract capacity (bounded by carrier network cap and sum of eligible lane caps)
        uncapped_contract = sum(
            min(
                dataset.carrier_profiles[cid].network_weekly_cap_ftl,
                eligible_lane_cap_by_carrier[cid],
            )
            for cid in compliant_carrier_ids
        )
        if uncapped_contract + usable_spot < total_demand:
            deficit = total_demand - (uncapped_contract + usable_spot)
            errors.append(
                FeasibilityIssue(
                    severity="error",
                    code="NETWORK_CAPACITY_SHORTFALL",
                    scenario_id=sid,
                    message=(
                        f"Network capacity shortfall in scenario '{sid}': total demand is "
                        f"{total_demand} FTL, but total compliant contract capacity "
                        f"({uncapped_contract} FTL) + usable spot ({usable_spot} FTL) = "
                        f"{uncapped_contract + usable_spot} FTL (shortfall of {deficit} FTL)."
                    ),
                )
            )
        else:
            share_limit_ftl = math.floor(max_share * total_demand + 1e-9)
            share_capped_contract = sum(
                min(
                    dataset.carrier_profiles[cid].network_weekly_cap_ftl,
                    eligible_lane_cap_by_carrier[cid],
                    share_limit_ftl,
                )
                for cid in compliant_carrier_ids
            )
            if share_capped_contract + usable_spot < total_demand:
                deficit = total_demand - (share_capped_contract + usable_spot)
                errors.append(
                    FeasibilityIssue(
                        severity="error",
                        code="SHARE_CAP_INFEASIBLE",
                        scenario_id=sid,
                        message=(
                            f"Max single-carrier share cap ({max_share:.0%}, <= {share_limit_ftl} FTL/carrier) "
                            f"is infeasible in scenario '{sid}': total demand is {total_demand} FTL, "
                            f"but share-capped contract capacity ({share_capped_contract} FTL) + "
                            f"usable spot ({usable_spot} FTL) = {share_capped_contract + usable_spot} FTL "
                            f"(shortfall of {deficit} FTL)."
                        ),
                    )
                )

    # 4. Commitment vs. eligible capacity & share-cap warnings
    min_scenario_demand = min(
        int(scenarios_df.loc[scenarios_df["scenario_id"] == sid, "demand_ftl"].sum())
        for sid in VALID_SCENARIOS
    )
    min_share_limit = math.floor(max_share * min_scenario_demand + 1e-9)

    for cid in compliant_carrier_ids:
        prof = dataset.carrier_profiles[cid]
        elig_lane_sum = eligible_lane_cap_by_carrier[cid]
        if prof.min_weekly_commit_ftl > elig_lane_sum:
            warnings.append(
                FeasibilityIssue(
                    severity="warning",
                    code="COMMIT_EXCEEDS_ELIGIBLE_LANE_CAP",
                    carrier_id=cid,
                    message=(
                        f"Carrier {cid} ({prof.carrier_name}) has min_weekly_commit_ftl="
                        f"{prof.min_weekly_commit_ftl}, which exceeds its sum of ADR-eligible "
                        f"lane caps ({elig_lane_sum} FTL); contracting it will incur shortfall penalties."
                    ),
                )
            )
        if prof.min_weekly_commit_ftl > min_share_limit:
            warnings.append(
                FeasibilityIssue(
                    severity="warning",
                    code="COMMIT_EXCEEDS_LOW_SHARE_CAP",
                    carrier_id=cid,
                    message=(
                        f"Carrier {cid} ({prof.carrier_name}) min_weekly_commit_ftl "
                        f"({prof.min_weekly_commit_ftl} FTL) exceeds the {max_share:.0%} share cap "
                        f"in the lowest-demand scenario ({min_share_limit} FTL), which may trigger "
                        f"shortfall penalties if contracted."
                    ),
                )
            )

    summary_messages = [issue.message for issue in errors] + [issue.message for issue in warnings]
    return FeasibilityReport(
        is_feasible=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        summary_messages=summary_messages,
    )


def compute_spot_baseline(dataset: Dataset) -> SpotBaselineResult:
    """Compute the 100% Spot Market baseline cost and flag any spot-cap breaches."""
    spot_rate = dict(zip(dataset.lanes_df["lane_id"], dataset.lanes_df["spot_rate_eur_per_ftl"]))
    spot_cap = dict(zip(dataset.lanes_df["lane_id"], dataset.lanes_df["spot_weekly_cap_ftl"]))

    scenario_costs: dict[str, float] = {sid: 0.0 for sid in VALID_SCENARIOS}
    breaches: list[dict[str, Any]] = []

    for row in dataset.scenarios_df.itertuples(index=False):
        sid = str(row.scenario_id)
        lid = str(row.lane_id)
        demand = int(row.demand_ftl)
        rate = float(spot_rate[lid])
        cap = int(spot_cap[lid])
        scenario_costs[sid] += demand * rate
        if demand > cap:
            breaches.append(
                {
                    "scenario_id": sid,
                    "lane_id": lid,
                    "demand_ftl": demand,
                    "spot_cap_ftl": cap,
                    "excess_ftl": demand - cap,
                }
            )

    expected_cost = sum(
        dataset.scenario_probs[sid] * scenario_costs[sid] for sid in VALID_SCENARIOS
    )
    return SpotBaselineResult(
        expected_cost_eur=round(expected_cost, 2),
        scenario_costs_eur={sid: round(val, 2) for sid, val in scenario_costs.items()},
        spot_cap_breaches=breaches,
        breach_count=len(breaches),
    )


def compute_single_carrier_baseline(
    dataset: Dataset, max_share: float = 0.60
) -> SingleCarrierBaselineResult:
    """Compute the cheapest single compliant carrier per-lane baseline and report all cap violations."""
    max_share = _validate_max_share(max_share)
    eligible_set = set(dataset.eligible_pairs)
    spot_rate = dict(zip(dataset.lanes_df["lane_id"], dataset.lanes_df["spot_rate_eur_per_ftl"]))

    eligible_df = dataset.carriers_df[
        dataset.carriers_df.apply(lambda r: (r["carrier_id"], r["lane_id"]) in eligible_set, axis=1)
    ]

    lane_assignments: dict[str, str] = {}
    lane_rate: dict[str, float] = {}
    lane_cap_assigned: dict[str, int] = {}
    violations: list[dict[str, Any]] = []

    for lid in dataset.lanes_df["lane_id"]:
        lid_str = str(lid)
        candidates = eligible_df.loc[eligible_df["lane_id"] == lid_str].sort_values(
            by=["contract_rate_eur_per_ftl", "carrier_id"], ascending=[True, True]
        )
        if candidates.empty:
            lane_assignments[lid_str] = "SPOT_FALLBACK"
            lane_rate[lid_str] = float(spot_rate[lid_str])
            lane_cap_assigned[lid_str] = 0
            violations.append(
                {
                    "type": "no_compliant_carrier",
                    "scenario_id": "ALL",
                    "lane_id": lid_str,
                    "carrier_id": None,
                    "message": f"Lane {lid_str} has no compliant carrier; defaulted to spot rate.",
                }
            )
        else:
            best = candidates.iloc[0]
            lane_assignments[lid_str] = str(best["carrier_id"])
            lane_rate[lid_str] = float(best["contract_rate_eur_per_ftl"])
            lane_cap_assigned[lid_str] = int(best["lane_weekly_cap_ftl"])

    scenario_costs: dict[str, float] = {sid: 0.0 for sid in VALID_SCENARIOS}

    for sid in VALID_SCENARIOS:
        s_rows = dataset.scenarios_df.loc[dataset.scenarios_df["scenario_id"] == sid]
        total_demand = int(s_rows["demand_ftl"].sum())
        carrier_totals: dict[str, int] = {}

        for row in s_rows.itertuples(index=False):
            lid = str(row.lane_id)
            demand = int(row.demand_ftl)
            cid = lane_assignments[lid]
            scenario_costs[sid] += demand * lane_rate[lid]

            if cid != "SPOT_FALLBACK":
                carrier_totals[cid] = carrier_totals.get(cid, 0) + demand
                if demand > lane_cap_assigned[lid]:
                    violations.append(
                        {
                            "type": "lane_cap",
                            "scenario_id": sid,
                            "lane_id": lid,
                            "carrier_id": cid,
                            "demand_ftl": demand,
                            "limit_ftl": lane_cap_assigned[lid],
                            "message": (
                                f"Scenario '{sid}', lane {lid}: {cid} assigned {demand} FTL "
                                f"> lane cap {lane_cap_assigned[lid]} FTL."
                            ),
                        }
                    )

        share_limit_ftl = max_share * total_demand
        for cid, total_ftl in sorted(carrier_totals.items()):
            prof = dataset.carrier_profiles[cid]
            if total_ftl > prof.network_weekly_cap_ftl:
                violations.append(
                    {
                        "type": "network_cap",
                        "scenario_id": sid,
                        "lane_id": "NETWORK",
                        "carrier_id": cid,
                        "demand_ftl": total_ftl,
                        "limit_ftl": prof.network_weekly_cap_ftl,
                        "message": (
                            f"Scenario '{sid}': {cid} assigned {total_ftl} FTL across network "
                            f"> network cap {prof.network_weekly_cap_ftl} FTL."
                        ),
                    }
                )
            if total_demand > 0 and total_ftl > share_limit_ftl + 1e-9:
                actual_share = total_ftl / total_demand
                violations.append(
                    {
                        "type": "share_cap",
                        "scenario_id": sid,
                        "lane_id": "NETWORK",
                        "carrier_id": cid,
                        "demand_ftl": total_ftl,
                        "limit_ftl": round(share_limit_ftl, 2),
                        "actual_share": round(actual_share, 4),
                        "message": (
                            f"Scenario '{sid}': {cid} holds {actual_share:.1%} share "
                            f"({total_ftl}/{total_demand} FTL) > {max_share:.0%} cap."
                        ),
                    }
                )

    expected_cost = sum(
        dataset.scenario_probs[sid] * scenario_costs[sid] for sid in VALID_SCENARIOS
    )
    counts_by_type: dict[str, int] = {
        "lane_cap": 0,
        "network_cap": 0,
        "share_cap": 0,
        "no_compliant_carrier": 0,
    }
    for v in violations:
        v_type = str(v["type"])
        counts_by_type[v_type] = counts_by_type.get(v_type, 0) + 1

    return SingleCarrierBaselineResult(
        expected_cost_eur=round(expected_cost, 2),
        scenario_costs_eur={sid: round(val, 2) for sid, val in scenario_costs.items()},
        lane_assignments=lane_assignments,
        violations=violations,
        violation_count=len(violations),
        violation_counts_by_type=counts_by_type,
    )
