"""European EV Battery ADR Class 9 Carrier & Contract-Mix Optimizer."""

from src.baseline import (
    FeasibilityIssue,
    FeasibilityReport,
    SingleCarrierBaselineResult,
    SpotBaselineResult,
    compute_single_carrier_baseline,
    compute_spot_baseline,
    run_pre_solve_checks,
)
from src.ingest import (
    CarrierProfile,
    Dataset,
    DataValidationError,
    EXPECTED_UN_NUMBER,
    REQUIRED_LANE_ADR_TIERS,
    VALID_ADR_TIERS,
    VALID_SCENARIOS,
    apply_scenario_adjustments,
    is_carrier_eligible,
    load_dataset,
    normalize_adr_tier,
)
from src.optimizer import (
    AnalysisBundle,
    BindingConstraint,
    OptimizationResult,
    run_full_analysis,
    solve_carrier_mix,
)

__all__ = [
    "AnalysisBundle",
    "BindingConstraint",
    "CarrierProfile",
    "Dataset",
    "DataValidationError",
    "EXPECTED_UN_NUMBER",
    "FeasibilityIssue",
    "FeasibilityReport",
    "OptimizationResult",
    "REQUIRED_LANE_ADR_TIERS",
    "SingleCarrierBaselineResult",
    "SpotBaselineResult",
    "VALID_ADR_TIERS",
    "VALID_SCENARIOS",
    "apply_scenario_adjustments",
    "compute_single_carrier_baseline",
    "compute_spot_baseline",
    "is_carrier_eligible",
    "load_dataset",
    "normalize_adr_tier",
    "run_full_analysis",
    "run_pre_solve_checks",
    "solve_carrier_mix",
]
