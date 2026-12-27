"""Executive trade-off memo generator with Demo Mode and 3-model Gemini fallback chain."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from src.optimizer import AnalysisBundle

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types

    _GENAI_AVAILABLE = True
except ImportError:  # pragma: no cover - allows Demo Mode if google-genai is not installed
    genai = None  # type: ignore[assignment]
    genai_errors = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    _GENAI_AVAILABLE = False


MODEL_CHAIN: list[str] = [
    "gemini-helium",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]
CLIENT_TIMEOUT_MS: int = 30_000

_SYSTEM_INSTRUCTION = (
    "You are an executive logistics advisor for European EV battery transport "
    "(ADR 2025 Class 9, UN 3480). Write a concise, plain-English executive memo "
    "(150 to 230 words) interpreting ONLY the pre-computed HiGHS solver summary JSON. "
    "NEVER perform new math, estimate missing numbers, or alter provided figures. "
    "Structure the memo with four short Markdown sections: "
    "**Bottom Line**, **Diversification & Compliance Trade-Off**, "
    "**Key Constraints & Risks** (or **Infeasibility Root Cause** if infeasible), "
    "and **Recommended Planner Actions**."
)


@dataclass
class MemoResult:
    """Structured output from Demo Mode or Live AI Mode memo generation."""

    memo_markdown: str
    mode: str  # "demo" | "live_ai" | "deterministic_fallback"
    model_used: str
    fallback_trace: list[str] = field(default_factory=list)
    metrics_payload: dict[str, Any] = field(default_factory=dict)


def build_summary_payload(bundle: AnalysisBundle) -> dict[str, Any]:
    """Assemble a compact metrics-only summary from solver outputs (never raw CSV rows)."""
    ds = bundle.dataset
    opt = bundle.optimization
    spot = bundle.spot_baseline
    single = bundle.single_carrier_baseline
    feas = bundle.feasibility

    payload: dict[str, Any] = {
        "scenario_controls": {
            "demand_surge_pct": round(float(ds.demand_surge_pct), 1),
            "spot_spike_pct": round(float(ds.spot_spike_pct), 1),
            "max_single_carrier_share_pct": round(float(opt.max_share) * 100.0, 1),
        },
        "solver": {
            "feasible": bool(opt.success),
            "status_message": opt.status_message,
            "solve_time_sec": opt.solve_time_sec,
        },
        "adr_compliance": {
            "un_number": "UN 3480 (ADR Class 9)",
            "disqualified_non_compliant_pairs": len(ds.disqualified_pairs),
        },
        "baselines": {
            "spot_100_expected_cost_eur": spot.expected_cost_eur,
            "spot_cap_breach_count": spot.breach_count,
            "single_carrier_expected_cost_eur": single.expected_cost_eur,
            "single_carrier_violation_count": single.violation_count,
            "single_carrier_violations_by_type": dict(single.violation_counts_by_type),
        },
    }

    if not opt.success or opt.expected_cost_eur is None:
        payload["infeasibility"] = {
            "diagnostics": list(opt.infeasibility_diagnostics[:8]),
            "pre_solve_error_count": len(feas.errors),
            "pre_solve_errors": [e.message for e in feas.errors[:6]],
        }
        return payload

    opt_cost = float(opt.expected_cost_eur)
    savings_vs_spot_eur = round(spot.expected_cost_eur - opt_cost, 2)
    savings_vs_spot_pct = (
        round((savings_vs_spot_eur / spot.expected_cost_eur) * 100.0, 2)
        if spot.expected_cost_eur > 0
        else 0.0
    )
    delta_vs_single_eur = round(opt_cost - single.expected_cost_eur, 2)
    delta_vs_single_pct = (
        round((delta_vs_single_eur / single.expected_cost_eur) * 100.0, 2)
        if single.expected_cost_eur > 0
        else 0.0
    )

    scenario_totals = {
        sid: float(vals["total_eur"]) for sid, vals in opt.scenario_costs.items()
    }
    min_scen = min(scenario_totals, key=scenario_totals.get)
    max_scen = max(scenario_totals, key=scenario_totals.get)

    # Prioritize binding constraints: share_cap > shortfall > spot_cap > network_cap > lane_cap
    priority = {
        "share_cap": 0,
        "shortfall": 1,
        "spot_cap": 2,
        "network_cap": 3,
        "lane_cap": 4,
    }
    sorted_binding = sorted(
        opt.binding_constraints,
        key=lambda bc: (priority.get(bc.constraint_type, 9), bc.scenario_id, bc.entity),
    )

    contracted_summary: list[dict[str, Any]] = []
    if not opt.carrier_summary_df.empty:
        for row in opt.carrier_summary_df.itertuples(index=False):
            if bool(row.contracted):
                contracted_summary.append(
                    {
                        "carrier_id": str(row.carrier_id),
                        "carrier_name": str(row.carrier_name),
                        "adr_tier": str(row.adr_tier),
                        "expected_ftl": float(row.expected_ftl),
                        "max_scenario_share_pct": float(row.max_scenario_share_pct),
                        "max_network_util_pct": float(row.max_network_util_pct),
                    }
                )

    payload["optimal_plan"] = {
        "expected_weekly_cost_eur": opt_cost,
        "cost_breakdown_eur": dict(opt.expected_cost_breakdown),
        "savings_vs_spot_eur": savings_vs_spot_eur,
        "savings_vs_spot_pct": savings_vs_spot_pct,
        "delta_vs_single_carrier_eur": delta_vs_single_eur,
        "delta_vs_single_carrier_pct": delta_vs_single_pct,
        "unconstrained_expected_cost_eur": opt.unconstrained_expected_cost_eur,
        "cost_of_diversification_eur": opt.cost_of_diversification_eur,
        "cost_of_diversification_pct": opt.cost_of_diversification_pct,
        "scenario_cost_spread": {
            "lowest_scenario": min_scen,
            "lowest_cost_eur": scenario_totals[min_scen],
            "highest_scenario": max_scen,
            "highest_cost_eur": scenario_totals[max_scen],
            "spread_eur": round(scenario_totals[max_scen] - scenario_totals[min_scen], 2),
        },
        "contracted_carrier_count": len(opt.contracted_carriers),
        "contracted_carriers": contracted_summary,
        "binding_constraint_count": len(opt.binding_constraints),
        "top_binding_constraints": [bc.message for bc in sorted_binding[:8]],
        "pre_solve_warnings": [w.message for w in feas.warnings[:5]],
    }
    return payload


def generate_deterministic_memo(
    bundle: AnalysisBundle,
    *,
    is_fallback: bool = False,
    fallback_trace: list[str] | None = None,
) -> MemoResult:
    """Build a crisp, deterministic plain-English executive memo from solver metrics."""
    payload = build_summary_payload(bundle)
    ctrl = payload["scenario_controls"]
    baselines = payload["baselines"]
    trace = list(fallback_trace or [])

    if not payload["solver"]["feasible"]:
        infeas = payload.get("infeasibility", {})
        diagnostics = infeas.get("diagnostics") or [
            "No feasible carrier mix satisfies all ADR, capacity, and share constraints."
        ]
        diag_bullets = "\n".join(f"- {d}" for d in diagnostics[:4])
        memo = (
            f"**Bottom Line**\n"
            f"The current scenario (**Demand Surge {ctrl['demand_surge_pct']:+.0f}%**, "
            f"**Spot Spike {ctrl['spot_spike_pct']:+.0f}%**, "
            f"**Max Single-Carrier Share {ctrl['max_single_carrier_share_pct']:.0f}%**) is "
            f"**infeasible** under strict ADR Class 9 (UN 3480) compliance and capacity limits. "
            f"For reference, 100% Spot would cost **€{baselines['spot_100_expected_cost_eur']:,.0f}/week** "
            f"with **{baselines['spot_cap_breach_count']} spot-cap breaches**.\n\n"
            f"**Infeasibility Root Cause**\n"
            f"{diag_bullets}\n\n"
            f"**Recommended Planner Actions**\n"
            f"- Relax the **Max Single-Carrier Share** cap or secure incremental ADR-certified weekly capacity on the constrained corridor(s).\n"
            f"- For `MUC-DUI` (damaged/defective packs), pre-qualify additional `adr_specialist` (SP 376 / P908) capacity before peak surges.\n"
            f"- Re-run the HiGHS solver after adjusting capacity or share limits to restore a feasible contract plan."
        )
        return MemoResult(
            memo_markdown=memo,
            mode="deterministic_fallback" if is_fallback else "demo",
            model_used="deterministic-fallback" if is_fallback else "deterministic-demo",
            fallback_trace=trace,
            metrics_payload=payload,
        )

    plan = payload["optimal_plan"]
    breakdown = plan["cost_breakdown_eur"]
    spread = plan["scenario_cost_spread"]
    cod_eur = plan["cost_of_diversification_eur"] or 0.0
    cod_pct = plan["cost_of_diversification_pct"] or 0.0

    if plan["delta_vs_single_carrier_eur"] >= 0:
        single_cmp = (
            f"**€{plan['delta_vs_single_carrier_eur']:,.0f}** "
            f"(+{plan['delta_vs_single_carrier_pct']:.1f}%) above the infeasible cheapest-single-carrier "
            f"heuristic, which incurs **{baselines['single_carrier_violation_count']} capacity/share violations**"
        )
    else:
        single_cmp = (
            f"**€{abs(plan['delta_vs_single_carrier_eur']):,.0f}** "
            f"({abs(plan['delta_vs_single_carrier_pct']):.1f}%) below the cheapest-single-carrier "
            f"heuristic while eliminating all **{baselines['single_carrier_violation_count']} violations**"
        )

    top_constraints = plan["top_binding_constraints"][:4]
    if top_constraints:
        constraints_md = "\n".join(f"- {c}" for c in top_constraints)
    else:
        constraints_md = "- No capacity, share, or commitment constraints are tightly binding."

    memo = (
        f"**Bottom Line**\n"
        f"Under **Demand Surge {ctrl['demand_surge_pct']:+.0f}%**, **Spot Spike {ctrl['spot_spike_pct']:+.0f}%**, "
        f"and a **{ctrl['max_single_carrier_share_pct']:.0f}% max carrier share**, the HiGHS-optimal plan achieves "
        f"an expected weekly cost of **€{plan['expected_weekly_cost_eur']:,.0f}** "
        f"(Contract: €{breakdown.get('contract_eur', 0.0):,.0f}, Spot: €{breakdown.get('spot_eur', 0.0):,.0f}, "
        f"Shortfall: €{breakdown.get('shortfall_eur', 0.0):,.0f}). This saves **€{plan['savings_vs_spot_eur']:,.0f}/week "
        f"({plan['savings_vs_spot_pct']:.1f}%)** vs. 100% Spot (which suffers {baselines['spot_cap_breach_count']} spot-cap breaches) "
        f"and sits {single_cmp}.\n\n"
        f"**Diversification & Compliance Trade-Off**\n"
        f"Capping any single carrier at **{ctrl['max_single_carrier_share_pct']:.0f}%** costs "
        f"**€{cod_eur:,.0f}/week (+{cod_pct:.2f}%)** relative to the uncapped MILP reference "
        f"(€{plan['unconstrained_expected_cost_eur']:,.0f}/week), spreading volume across "
        f"**{plan['contracted_carrier_count']} ADR-compliant carriers** while disqualifying "
        f"**{payload['adr_compliance']['disqualified_non_compliant_pairs']}** non-compliant carrier-lane bids. "
        f"Weekly cost spans **€{spread['lowest_cost_eur']:,.0f}** (`{spread['lowest_scenario']}`) to "
        f"**€{spread['highest_cost_eur']:,.0f}** (`{spread['highest_scenario']}`).\n\n"
        f"**Key Constraints & Risks** ({plan['binding_constraint_count']} binding across scenarios)\n"
        f"{constraints_md}\n\n"
        f"**Recommended Planner Actions**\n"
        f"- Lock in weekly contracts with the {plan['contracted_carrier_count']} selected ADR Class 9 carriers to insulate against spot volatility.\n"
        f"- Monitor the binding lane/share limits above ahead of `High` and `Disruption_Surge` weeks, and review minimum-commitment exposure during `Low` demand weeks."
    )

    return MemoResult(
        memo_markdown=memo,
        mode="deterministic_fallback" if is_fallback else "demo",
        model_used="deterministic-fallback" if is_fallback else "deterministic-demo",
        fallback_trace=trace,
        metrics_payload=payload,
    )


def _is_timeout_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        isinstance(exc, TimeoutError)
        or "timeout" in name
        or "timed out" in msg
        or "deadline" in msg
    )


def _build_generate_config(*, use_thinking: bool) -> Any:
    """Build GenerateContentConfig, optionally with ThinkingConfig(LOW)."""
    kwargs: dict[str, Any] = {
        "system_instruction": _SYSTEM_INSTRUCTION,
        "temperature": 0.2,
        "max_output_tokens": 550,
    }
    if use_thinking and types is not None and hasattr(types, "ThinkingConfig"):
        thinking_level_enum = getattr(types, "ThinkingLevel", None)
        if thinking_level_enum is not None and hasattr(thinking_level_enum, "LOW"):
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=thinking_level_enum.LOW
            )
    return types.GenerateContentConfig(**kwargs)


def generate_live_ai_memo(
    bundle: AnalysisBundle,
    api_key: str | None = None,
) -> MemoResult:
    """Generate an executive memo via Gemini API using the 3-model fallback chain.

    Falls back to deterministic summary only if credentials are unavailable,
    `google-genai` is not installed, or all 3 models fail.
    """
    payload = build_summary_payload(bundle)
    trace: list[str] = []

    if not _GENAI_AVAILABLE or genai is None or types is None:
        trace.append("google-genai package is not installed; using deterministic fallback.")
        return generate_deterministic_memo(bundle, is_fallback=True, fallback_trace=trace)

    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        trace.append("GEMINI_API_KEY not found in st.secrets or environment; using deterministic fallback.")
        return generate_deterministic_memo(bundle, is_fallback=True, fallback_trace=trace)

    prompt = (
        "Generate an executive trade-off memo for an EV battery logistics planner "
        "strictly from this HiGHS optimization summary JSON:\n\n"
        f"```json\n{json.dumps(payload, indent=2)}\n```"
    )

    try:
        client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=CLIENT_TIMEOUT_MS),
        )
    except Exception as exc:  # pragma: no cover - defensive client init guard
        trace.append(f"Failed to initialize Gemini client: {type(exc).__name__}: {exc}")
        return generate_deterministic_memo(bundle, is_fallback=True, fallback_trace=trace)

    server_err_cls = getattr(genai_errors, "ServerError", Exception)
    client_err_cls = getattr(genai_errors, "ClientError", Exception)

    for model_name in MODEL_CHAIN:
        for use_thinking in (True, False):
            try:
                config = _build_generate_config(use_thinking=use_thinking)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                text = (getattr(response, "text", None) or "").strip()
                if text:
                    return MemoResult(
                        memo_markdown=text,
                        mode="live_ai",
                        model_used=model_name,
                        fallback_trace=trace,
                        metrics_payload=payload,
                    )
                trace.append(f"{model_name} returned an empty response.")
                break
            except server_err_cls as exc:
                code = getattr(exc, "code", None)
                trace.append(f"{model_name} ServerError ({code}): {exc}")
                break  # Step down to next model (e.g., 503)
            except client_err_cls as exc:
                code = getattr(exc, "code", None)
                err_text = str(exc)
                if code == 429:
                    trace.append(f"{model_name} ClientError (429 rate limit/quota): {exc}")
                    break  # Step down to next model
                # If the model rejects ThinkingConfig (e.g., 400 InvalidArgument), retry same model without it
                if use_thinking and (
                    code == 400
                    or "thinking" in err_text.lower()
                    or "unsupported" in err_text.lower()
                ):
                    trace.append(
                        f"{model_name} rejected ThinkingConfig ({code}); retrying without ThinkingConfig."
                    )
                    continue
                trace.append(f"{model_name} ClientError ({code}): {exc}")
                break
            except Exception as exc:
                if _is_timeout_error(exc):
                    trace.append(f"{model_name} timed out after {CLIENT_TIMEOUT_MS // 1000}s: {exc}")
                    break  # Step down to next model
                if use_thinking and "thinking" in str(exc).lower():
                    trace.append(
                        f"{model_name} rejected ThinkingConfig locally ({type(exc).__name__}); retrying without it."
                    )
                    continue
                trace.append(f"{model_name} error ({type(exc).__name__}): {exc}")
                break

    trace.append("All models in MODEL_CHAIN failed; falling back to deterministic summary.")
    return generate_deterministic_memo(bundle, is_fallback=True, fallback_trace=trace)


def generate_executive_memo(
    bundle: AnalysisBundle,
    *,
    live_ai: bool = False,
    api_key: str | None = None,
) -> MemoResult:
    """Unified entry point: Demo Mode (default, zero API calls) or Live AI Mode."""
    if live_ai:
        return generate_live_ai_memo(bundle, api_key=api_key)
    return generate_deterministic_memo(bundle, is_fallback=False)
