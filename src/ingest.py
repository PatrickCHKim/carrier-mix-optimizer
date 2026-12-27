"""CSV ingestion, strict schema validation, ADR compliance normalization, and scenario scaling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

VALID_ADR_TIERS: tuple[str, ...] = ("non_adr", "adr_standard", "adr_specialist")
REQUIRED_LANE_ADR_TIERS: tuple[str, ...] = ("adr_standard", "adr_specialist")
VALID_SCENARIOS: tuple[str, ...] = ("Low", "Expected", "High", "Disruption_Surge")
EXPECTED_UN_NUMBER: str = "UN 3480"

LANES_REQUIRED_COLUMNS: tuple[str, ...] = (
    "lane_id",
    "origin",
    "destination",
    "distance_km",
    "cargo_type",
    "un_number",
    "required_adr_tier",
    "spot_rate_eur_per_ftl",
    "spot_weekly_cap_ftl",
)

CARRIERS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "carrier_id",
    "carrier_name",
    "adr_tier",
    "lane_id",
    "contract_rate_eur_per_ftl",
    "lane_weekly_cap_ftl",
    "network_weekly_cap_ftl",
    "min_weekly_commit_ftl",
    "shortfall_penalty_eur_per_ftl",
)

SCENARIOS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "probability",
    "lane_id",
    "demand_ftl",
)

_ADR_TIER_RANK: dict[str, int] = {
    "non_adr": 0,
    "adr_standard": 1,
    "adr_specialist": 2,
}


class DataValidationError(ValueError):
    """Raised when input CSV data violates SPEC.md schema or domain rules."""


@dataclass(frozen=True)
class CarrierProfile:
    """Carrier-level attributes validated to be consistent across all rate-card rows."""

    carrier_id: str
    carrier_name: str
    adr_tier: str
    network_weekly_cap_ftl: int
    min_weekly_commit_ftl: int
    shortfall_penalty_eur_per_ftl: float


@dataclass
class Dataset:
    """Validated, typed dataset ready for pre-solve checks, baselining, and optimization."""

    lanes_df: pd.DataFrame
    carriers_df: pd.DataFrame
    scenarios_df: pd.DataFrame
    carrier_profiles: dict[str, CarrierProfile]
    scenario_probs: dict[str, float]
    eligible_pairs: list[tuple[str, str]]
    disqualified_pairs: list[dict[str, str]]
    demand_surge_pct: float = 0.0
    spot_spike_pct: float = 0.0


def normalize_adr_tier(value: str) -> str:
    """Normalize an ADR compliance tier string to its canonical lowercase enum."""
    if not isinstance(value, str):
        raise DataValidationError(f"ADR tier must be a string, got {type(value).__name__}: {value!r}")
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized not in VALID_ADR_TIERS:
        raise DataValidationError(
            f"Invalid ADR tier {value!r}; expected one of {VALID_ADR_TIERS}."
        )
    return normalized


def is_carrier_eligible(carrier_tier: str, required_tier: str) -> bool:
    """Return True iff carrier_tier meets or exceeds required_tier under ADR 2025 UN 3480 rules.

    - non_adr: never eligible for any UN 3480 lane.
    - adr_standard: eligible for adr_standard lanes only.
    - adr_specialist: eligible for both adr_standard and adr_specialist lanes.
    """
    c_tier = normalize_adr_tier(carrier_tier)
    r_tier = normalize_adr_tier(required_tier)
    if r_tier not in REQUIRED_LANE_ADR_TIERS:
        raise DataValidationError(
            f"Lane required_adr_tier must be one of {REQUIRED_LANE_ADR_TIERS}, got {required_tier!r}."
        )
    if c_tier == "non_adr":
        return False
    return _ADR_TIER_RANK[c_tier] >= _ADR_TIER_RANK[r_tier]


def _check_required_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"{name} is missing required columns: {missing}")


def _require_non_empty_str_series(series: pd.Series, col_name: str, table_name: str) -> pd.Series:
    if series.isna().any():
        raise DataValidationError(f"{table_name}.{col_name} contains missing values.")
    cleaned = series.astype(str).str.strip()
    if (cleaned == "").any():
        raise DataValidationError(f"{table_name}.{col_name} contains empty strings.")
    return cleaned


def _require_int_series(
    series: pd.Series, col_name: str, table_name: str, *, min_value: int
) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise DataValidationError(f"{table_name}.{col_name} contains non-numeric or missing values.")
    if not np.all(np.isclose(numeric.to_numpy(dtype=float), np.round(numeric.to_numpy(dtype=float)))):
        raise DataValidationError(f"{table_name}.{col_name} must contain integer values.")
    ints = numeric.round().astype(int)
    if (ints < min_value).any():
        raise DataValidationError(
            f"{table_name}.{col_name} contains values < {min_value}."
        )
    return ints


def _require_float_series(
    series: pd.Series,
    col_name: str,
    table_name: str,
    *,
    min_value: float,
    strictly_greater: bool = False,
) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise DataValidationError(f"{table_name}.{col_name} contains non-numeric or missing values.")
    floats = numeric.astype(float)
    if strictly_greater:
        if (floats <= min_value).any():
            raise DataValidationError(
                f"{table_name}.{col_name} must be strictly greater than {min_value}."
            )
    else:
        if (floats < min_value).any():
            raise DataValidationError(
                f"{table_name}.{col_name} must be >= {min_value}."
            )
    return floats


def _validate_lanes(df: pd.DataFrame) -> pd.DataFrame:
    _check_required_columns(df, LANES_REQUIRED_COLUMNS, "lanes.csv")
    if df.empty:
        raise DataValidationError("lanes.csv must contain at least one lane.")

    lanes = df.loc[:, list(LANES_REQUIRED_COLUMNS)].copy()
    for col in ("lane_id", "origin", "destination", "cargo_type", "un_number", "required_adr_tier"):
        lanes[col] = _require_non_empty_str_series(lanes[col], col, "lanes.csv")

    if lanes["lane_id"].duplicated().any():
        dups = lanes.loc[lanes["lane_id"].duplicated(), "lane_id"].unique().tolist()
        raise DataValidationError(f"lanes.csv has duplicate lane_id values: {dups}")

    bad_un = lanes.loc[lanes["un_number"] != EXPECTED_UN_NUMBER, "un_number"].unique().tolist()
    if bad_un:
        raise DataValidationError(
            f"lanes.csv un_number must equal {EXPECTED_UN_NUMBER!r}, found: {bad_un}"
        )

    lanes["required_adr_tier"] = lanes["required_adr_tier"].map(normalize_adr_tier)
    bad_tiers = set(lanes["required_adr_tier"]) - set(REQUIRED_LANE_ADR_TIERS)
    if bad_tiers:
        raise DataValidationError(
            f"lanes.csv required_adr_tier must be in {REQUIRED_LANE_ADR_TIERS}, found: {sorted(bad_tiers)}"
        )

    lanes["distance_km"] = _require_int_series(lanes["distance_km"], "distance_km", "lanes.csv", min_value=1)
    lanes["spot_rate_eur_per_ftl"] = _require_float_series(
        lanes["spot_rate_eur_per_ftl"],
        "spot_rate_eur_per_ftl",
        "lanes.csv",
        min_value=0.0,
        strictly_greater=True,
    )
    lanes["spot_weekly_cap_ftl"] = _require_int_series(
        lanes["spot_weekly_cap_ftl"], "spot_weekly_cap_ftl", "lanes.csv", min_value=0
    )
    return lanes.reset_index(drop=True)


def _validate_carriers(
    df: pd.DataFrame, valid_lane_ids: set[str]
) -> tuple[pd.DataFrame, dict[str, CarrierProfile]]:
    _check_required_columns(df, CARRIERS_REQUIRED_COLUMNS, "carriers.csv")
    if df.empty:
        raise DataValidationError("carriers.csv must contain at least one carrier rate-card row.")

    carriers = df.loc[:, list(CARRIERS_REQUIRED_COLUMNS)].copy()
    for col in ("carrier_id", "carrier_name", "adr_tier", "lane_id"):
        carriers[col] = _require_non_empty_str_series(carriers[col], col, "carriers.csv")

    carriers["adr_tier"] = carriers["adr_tier"].map(normalize_adr_tier)

    unknown_lanes = sorted(set(carriers["lane_id"]) - valid_lane_ids)
    if unknown_lanes:
        raise DataValidationError(
            f"carriers.csv references unknown lane_id(s) not in lanes.csv: {unknown_lanes}"
        )

    dup_mask = carriers.duplicated(subset=["carrier_id", "lane_id"], keep=False)
    if dup_mask.any():
        dups = (
            carriers.loc[dup_mask, ["carrier_id", "lane_id"]]
            .drop_duplicates()
            .to_dict(orient="records")
        )
        raise DataValidationError(f"carriers.csv has duplicate (carrier_id, lane_id) keys: {dups}")

    carriers["contract_rate_eur_per_ftl"] = _require_float_series(
        carriers["contract_rate_eur_per_ftl"],
        "contract_rate_eur_per_ftl",
        "carriers.csv",
        min_value=0.0,
        strictly_greater=True,
    )
    carriers["lane_weekly_cap_ftl"] = _require_int_series(
        carriers["lane_weekly_cap_ftl"], "lane_weekly_cap_ftl", "carriers.csv", min_value=0
    )
    carriers["network_weekly_cap_ftl"] = _require_int_series(
        carriers["network_weekly_cap_ftl"], "network_weekly_cap_ftl", "carriers.csv", min_value=0
    )
    carriers["min_weekly_commit_ftl"] = _require_int_series(
        carriers["min_weekly_commit_ftl"], "min_weekly_commit_ftl", "carriers.csv", min_value=0
    )
    carriers["shortfall_penalty_eur_per_ftl"] = _require_float_series(
        carriers["shortfall_penalty_eur_per_ftl"],
        "shortfall_penalty_eur_per_ftl",
        "carriers.csv",
        min_value=0.0,
        strictly_greater=False,
    )

    carrier_level_cols = (
        "carrier_name",
        "adr_tier",
        "network_weekly_cap_ftl",
        "min_weekly_commit_ftl",
        "shortfall_penalty_eur_per_ftl",
    )
    profiles: dict[str, CarrierProfile] = {}
    for carrier_id, group in carriers.groupby("carrier_id", sort=True):
        for col in carrier_level_cols:
            if group[col].nunique(dropna=False) > 1:
                raise DataValidationError(
                    f"carriers.csv has inconsistent {col} values for carrier_id={carrier_id!r}: "
                    f"{group[col].unique().tolist()}"
                )
        first = group.iloc[0]
        net_cap = int(first["network_weekly_cap_ftl"])
        min_commit = int(first["min_weekly_commit_ftl"])
        if min_commit > net_cap:
            raise DataValidationError(
                f"carriers.csv carrier_id={carrier_id!r} has min_weekly_commit_ftl ({min_commit}) "
                f"> network_weekly_cap_ftl ({net_cap})."
            )
        profiles[str(carrier_id)] = CarrierProfile(
            carrier_id=str(carrier_id),
            carrier_name=str(first["carrier_name"]),
            adr_tier=str(first["adr_tier"]),
            network_weekly_cap_ftl=net_cap,
            min_weekly_commit_ftl=min_commit,
            shortfall_penalty_eur_per_ftl=float(first["shortfall_penalty_eur_per_ftl"]),
        )

    return carriers.reset_index(drop=True), profiles


def _validate_scenarios(
    df: pd.DataFrame, valid_lane_ids: set[str]
) -> tuple[pd.DataFrame, dict[str, float]]:
    _check_required_columns(df, SCENARIOS_REQUIRED_COLUMNS, "scenarios.csv")
    if df.empty:
        raise DataValidationError("scenarios.csv must not be empty.")

    scenarios = df.loc[:, list(SCENARIOS_REQUIRED_COLUMNS)].copy()
    scenarios["scenario_id"] = _require_non_empty_str_series(
        scenarios["scenario_id"], "scenario_id", "scenarios.csv"
    )
    scenarios["lane_id"] = _require_non_empty_str_series(
        scenarios["lane_id"], "lane_id", "scenarios.csv"
    )

    invalid_scenarios = sorted(set(scenarios["scenario_id"]) - set(VALID_SCENARIOS))
    if invalid_scenarios:
        raise DataValidationError(
            f"scenarios.csv has invalid scenario_id values: {invalid_scenarios}; "
            f"expected subset of {VALID_SCENARIOS}."
        )

    unknown_lanes = sorted(set(scenarios["lane_id"]) - valid_lane_ids)
    if unknown_lanes:
        raise DataValidationError(
            f"scenarios.csv references unknown lane_id(s) not in lanes.csv: {unknown_lanes}"
        )

    dup_mask = scenarios.duplicated(subset=["scenario_id", "lane_id"], keep=False)
    if dup_mask.any():
        dups = (
            scenarios.loc[dup_mask, ["scenario_id", "lane_id"]]
            .drop_duplicates()
            .to_dict(orient="records")
        )
        raise DataValidationError(
            f"scenarios.csv has duplicate (scenario_id, lane_id) keys: {dups}"
        )

    scenarios["probability"] = _require_float_series(
        scenarios["probability"],
        "probability",
        "scenarios.csv",
        min_value=0.0,
        strictly_greater=True,
    )
    if (scenarios["probability"] > 1.0).any():
        raise DataValidationError("scenarios.csv probability must be in (0, 1].")

    scenarios["demand_ftl"] = _require_int_series(
        scenarios["demand_ftl"], "demand_ftl", "scenarios.csv", min_value=0
    )

    # Check probability consistency per scenario_id
    scenario_probs: dict[str, float] = {}
    for scenario_id in VALID_SCENARIOS:
        sub = scenarios.loc[scenarios["scenario_id"] == scenario_id]
        if sub.empty:
            raise DataValidationError(
                f"scenarios.csv is missing required scenario_id={scenario_id!r}."
            )
        unique_probs = sub["probability"].unique()
        if len(unique_probs) > 1 and not np.allclose(unique_probs, unique_probs[0], atol=1e-9):
            raise DataValidationError(
                f"scenarios.csv has inconsistent probabilities for scenario_id={scenario_id!r}: "
                f"{unique_probs.tolist()}"
            )
        scenario_probs[scenario_id] = float(unique_probs[0])

    prob_sum = sum(scenario_probs.values())
    if not np.isclose(prob_sum, 1.0, atol=1e-6):
        raise DataValidationError(
            f"scenarios.csv scenario probabilities must sum to 1.0 (±1e-6), got {prob_sum:.8f}."
        )

    # Enforce complete Cartesian coverage of all scenarios x all lanes
    expected_pairs = {(s, l) for s in VALID_SCENARIOS for l in valid_lane_ids}
    actual_pairs = set(zip(scenarios["scenario_id"], scenarios["lane_id"]))
    missing_pairs = sorted(expected_pairs - actual_pairs)
    if missing_pairs:
        raise DataValidationError(
            f"scenarios.csv is missing (scenario_id, lane_id) rows: {missing_pairs}"
        )

    return scenarios.reset_index(drop=True), scenario_probs


def _compute_eligibility(
    lanes_df: pd.DataFrame, carriers_df: pd.DataFrame
) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    lane_tier_map = dict(zip(lanes_df["lane_id"], lanes_df["required_adr_tier"]))
    eligible: list[tuple[str, str]] = []
    disqualified: list[dict[str, str]] = []

    for row in carriers_df.itertuples(index=False):
        required_tier = lane_tier_map[row.lane_id]
        if is_carrier_eligible(row.adr_tier, required_tier):
            eligible.append((row.carrier_id, row.lane_id))
        else:
            if row.adr_tier == "non_adr":
                reason = "Carrier lacks ADR Class 9 (UN 3480) certification."
            else:
                reason = (
                    f"Carrier tier '{row.adr_tier}' does not meet lane requirement "
                    f"'{required_tier}' (SP 376 / P908 damaged-pack equipment required)."
                )
            disqualified.append(
                {
                    "carrier_id": str(row.carrier_id),
                    "carrier_name": str(row.carrier_name),
                    "carrier_adr_tier": str(row.adr_tier),
                    "lane_id": str(row.lane_id),
                    "required_adr_tier": str(required_tier),
                    "reason": reason,
                }
            )

    eligible.sort()
    return eligible, disqualified


def load_dataset(data_dir: str | Path = "data") -> Dataset:
    """Load and validate lanes.csv, carriers.csv, and scenarios.csv from data_dir."""
    base = Path(data_dir)
    lanes_path = base / "lanes.csv"
    carriers_path = base / "carriers.csv"
    scenarios_path = base / "scenarios.csv"

    for path in (lanes_path, carriers_path, scenarios_path):
        if not path.is_file():
            raise DataValidationError(f"Required data file not found: {path}")

    lanes_df = _validate_lanes(pd.read_csv(lanes_path))
    valid_lane_ids = set(lanes_df["lane_id"])
    carriers_df, carrier_profiles = _validate_carriers(pd.read_csv(carriers_path), valid_lane_ids)
    scenarios_df, scenario_probs = _validate_scenarios(pd.read_csv(scenarios_path), valid_lane_ids)
    eligible_pairs, disqualified_pairs = _compute_eligibility(lanes_df, carriers_df)

    return Dataset(
        lanes_df=lanes_df,
        carriers_df=carriers_df,
        scenarios_df=scenarios_df,
        carrier_profiles=carrier_profiles,
        scenario_probs=scenario_probs,
        eligible_pairs=eligible_pairs,
        disqualified_pairs=disqualified_pairs,
        demand_surge_pct=0.0,
        spot_spike_pct=0.0,
    )


def apply_scenario_adjustments(
    dataset: Dataset,
    demand_surge_pct: float = 0.0,
    spot_spike_pct: float = 0.0,
) -> Dataset:
    """Return a copy of dataset with Demand Surge (%) and Spot-Rate Spike (%) applied.

    Per SPEC.md Section 3:
    - Demand Surge (%): scales every positive scenario-lane demand to
      max(1, round(demand_ftl * (1 + demand_surge_pct / 100))) (0 stays 0).
    - Spot-Rate Spike (%): scales every lane's spot rate to
      spot_rate_eur_per_ftl * (1 + spot_spike_pct / 100).
    """
    if demand_surge_pct <= -100.0:
        raise DataValidationError(
            f"demand_surge_pct must be > -100%, got {demand_surge_pct}."
        )
    if spot_spike_pct <= -100.0:
        raise DataValidationError(
            f"spot_spike_pct must be > -100%, got {spot_spike_pct}."
        )

    lanes_adj = dataset.lanes_df.copy()
    spot_multiplier = 1.0 + (spot_spike_pct / 100.0)
    lanes_adj["spot_rate_eur_per_ftl"] = (
        lanes_adj["spot_rate_eur_per_ftl"] * spot_multiplier
    ).round(2)

    scenarios_adj = dataset.scenarios_df.copy()
    demand_multiplier = 1.0 + (demand_surge_pct / 100.0)
    scaled_demands = []
    for base_demand in scenarios_adj["demand_ftl"]:
        d = int(base_demand)
        if d > 0:
            scaled_demands.append(max(1, int(round(d * demand_multiplier))))
        else:
            scaled_demands.append(0)
    scenarios_adj["demand_ftl"] = scaled_demands

    return Dataset(
        lanes_df=lanes_adj,
        carriers_df=dataset.carriers_df.copy(),
        scenarios_df=scenarios_adj,
        carrier_profiles=dict(dataset.carrier_profiles),
        scenario_probs=dict(dataset.scenario_probs),
        eligible_pairs=list(dataset.eligible_pairs),
        disqualified_pairs=list(dataset.disqualified_pairs),
        demand_surge_pct=float(demand_surge_pct),
        spot_spike_pct=float(spot_spike_pct),
    )
