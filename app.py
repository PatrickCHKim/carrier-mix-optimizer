"""Interactive Streamlit & Plotly dashboard for the European EV Battery Carrier-Mix Optimizer."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ai_memo import MemoResult, generate_executive_memo
from src.ingest import VALID_SCENARIOS
from src.optimizer import AnalysisBundle, run_full_analysis

DATA_DIR = Path(__file__).resolve().parent / "data"
MAX_LIVE_AI_RUNS = 3

SCENARIO_LABELS: dict[str, str] = {
    "Low": "Low (15%)",
    "Expected": "Expected (55%)",
    "High": "High (20%)",
    "Disruption_Surge": "Disruption Surge (10%)",
}


def _get_gemini_api_key() -> str | None:
    """Read GEMINI_API_KEY from st.secrets or environment without failing if secrets.toml is absent."""
    try:
        secret_val = st.secrets.get("GEMINI_API_KEY")
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    return env_val or None


def _build_strategy_cost_chart(bundle: AnalysisBundle) -> go.Figure:
    """Build grouped bar chart comparing Optimal vs. 100% Spot vs. Single-Carrier across scenarios."""
    opt = bundle.optimization
    spot = bundle.spot_baseline
    single = bundle.single_carrier_baseline

    categories = [SCENARIO_LABELS[s] for s in VALID_SCENARIOS] + ["Expected (Weighted)"]
    spot_vals = [spot.scenario_costs_eur[s] for s in VALID_SCENARIOS] + [spot.expected_cost_eur]
    single_vals = [single.scenario_costs_eur[s] for s in VALID_SCENARIOS] + [
        single.expected_cost_eur
    ]

    fig = go.Figure()
    if opt.success and opt.expected_cost_eur is not None:
        opt_vals = [opt.scenario_costs[s]["total_eur"] for s in VALID_SCENARIOS] + [
            opt.expected_cost_eur
        ]
        fig.add_trace(
            go.Bar(
                name="Optimal Mix (HiGHS)",
                x=categories,
                y=opt_vals,
                marker_color="#1f77b4",
                text=[f"€{v:,.0f}" for v in opt_vals],
                textposition="outside",
            )
        )

    fig.add_trace(
        go.Bar(
            name="100% Spot Baseline",
            x=categories,
            y=spot_vals,
            marker_color="#d62728",
            text=[f"€{v:,.0f}" for v in spot_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Cheapest Single-Carrier (Unconstrained)",
            x=categories,
            y=single_vals,
            marker_color="#ff7f0e",
            text=[f"€{v:,.0f}" for v in single_vals],
            textposition="outside",
        )
    )

    fig.update_layout(
        barmode="group",
        yaxis_title="Weekly Freight Cost (EUR)",
        xaxis_title="Demand Scenario",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=20, r=20, t=50, b=20),
        height=420,
    )
    return fig


def _build_allocation_mix_chart(bundle: AnalysisBundle, selected_view: str) -> go.Figure:
    """Build stacked bar chart of Weekly FTL Allocation Mix by Carrier and Lane."""
    alloc_df = bundle.optimization.allocations_df.copy()
    if selected_view == "Expected (Probability-Weighted)":
        alloc_df["weighted_ftl"] = alloc_df["ftl"] * alloc_df["probability"]
        grouped = (
            alloc_df.groupby(["lane_id", "carrier_name", "source"], as_index=False)["weighted_ftl"]
            .sum()
            .rename(columns={"weighted_ftl": "weekly_ftl"})
        )
        grouped["weekly_ftl"] = grouped["weekly_ftl"].round(2)
        y_title = "Expected Weekly FTLs"
    else:
        filtered = alloc_df[alloc_df["scenario_id"] == selected_view]
        grouped = (
            filtered.groupby(["lane_id", "carrier_name", "source"], as_index=False)["ftl"]
            .sum()
            .rename(columns={"ftl": "weekly_ftl"})
        )
        y_title = f"Weekly FTLs ({selected_view})"

    lane_order = bundle.dataset.lanes_df["lane_id"].astype(str).tolist()
    color_map = {"Compliant Spot Market": "#d62728"}

    fig = px.bar(
        grouped,
        x="lane_id",
        y="weekly_ftl",
        color="carrier_name",
        category_orders={"lane_id": lane_order},
        color_discrete_map=color_map,
        labels={
            "lane_id": "EV Battery Corridor (Lane)",
            "weekly_ftl": y_title,
            "carrier_name": "Carrier / Source",
        },
        text="weekly_ftl",
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="inside")
    fig.update_layout(
        barmode="stack",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=20, r=20, t=50, b=20),
        height=420,
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="EV Battery Carrier-Mix Optimizer (ADR Class 9)",
        page_icon="🔋",
        layout="wide",
    )

    # Initialize session state for Live AI call capping and memo storage
    if "live_ai_runs" not in st.session_state:
        st.session_state["live_ai_runs"] = 0
    if "live_memo_cache" not in st.session_state:
        st.session_state["live_memo_cache"] = {}

    st.title("🔋 European EV Battery Carrier & Contract-Mix Optimizer")
    st.caption(
        "ADR 2025 Class 9 (UN 3480) · Two-Stage Stochastic MILP solved with SciPy HiGHS · "
        "Strict compliance, capacity, and diversification enforcement"
    )

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("Scenario Controls")
        demand_surge_pct = st.slider(
            "Demand Surge (%)",
            min_value=-20,
            max_value=50,
            value=0,
            step=5,
            key="demand_surge_pct",
            help="Scales weekly FTL demand across all 4 scenarios and 6 EV corridors.",
        )
        spot_spike_pct = st.slider(
            "Spot-Rate Spike (%)",
            min_value=0,
            max_value=80,
            value=0,
            step=5,
            key="spot_spike_pct",
            help="Applies a percentage surcharge to compliant spot-market FTL rates.",
        )
        max_share_pct = st.slider(
            "Max Single-Carrier Share (%)",
            min_value=30,
            max_value=100,
            value=60,
            step=5,
            key="max_share_pct",
            help="Caps the share of total network FTLs any single carrier can haul in a scenario.",
        )

        st.divider()
        st.header("Executive Memo Mode")
        demo_mode = st.toggle(
            "Demo Mode (zero API calls)",
            value=True,
            key="demo_mode",
            help="Default ON. Turn OFF to enable Live AI Mode using Gemini (capped at 3 runs/session).",
        )

        api_key = _get_gemini_api_key()
        runs_used = int(st.session_state["live_ai_runs"])
        runs_remaining = max(0, MAX_LIVE_AI_RUNS - runs_used)

        if demo_mode:
            st.success("Demo Mode active — deterministic memo, 0 API calls.")
        else:
            st.info(
                f"Live AI Mode active — **{runs_used} / {MAX_LIVE_AI_RUNS}** runs used "
                f"({runs_remaining} remaining)."
            )
            if api_key:
                st.caption("`GEMINI_API_KEY` detected (loaded securely from secrets/env).")
            else:
                st.warning(
                    "`GEMINI_API_KEY` not found in `st.secrets` or environment. "
                    "Live calls will fall back to the deterministic summary."
                )

    # --- Run Deterministic Optimization Pipeline ---
    bundle = run_full_analysis(
        data_dir=DATA_DIR,
        demand_surge_pct=float(demand_surge_pct),
        spot_spike_pct=float(spot_spike_pct),
        max_share=float(max_share_pct) / 100.0,
    )
    opt = bundle.optimization
    spot = bundle.spot_baseline
    single = bundle.single_carrier_baseline

    # --- Infeasibility / Pre-Solve Alert Banner ---
    if not opt.success:
        diag_lines: list[str] = []
        for msg in opt.infeasibility_diagnostics:
            if msg not in diag_lines:
                diag_lines.append(msg)
        for err in bundle.feasibility.errors:
            if err.message not in diag_lines:
                diag_lines.append(err.message)

        bullets = "\n".join(f"- {line}" for line in diag_lines)
        st.error(
            f"**Infeasible Scenario Detected** — HiGHS could not find a feasible ADR-compliant "
            f"carrier mix at Demand Surge `{demand_surge_pct:+d}%` and Max Single-Carrier Share `{max_share_pct}%`:\n\n"
            f"{bullets}"
        )
    elif bundle.feasibility.warnings:
        warn_bullets = "\n".join(f"- {w.message}" for w in bundle.feasibility.warnings)
        st.warning(f"**Pre-Solve Advisories ({len(bundle.feasibility.warnings)})**:\n\n{warn_bullets}")

    # --- Top KPI Cards ---
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    if opt.success and opt.expected_cost_eur is not None:
        savings_vs_spot = spot.expected_cost_eur - opt.expected_cost_eur
        savings_pct = (
            (savings_vs_spot / spot.expected_cost_eur) * 100.0
            if spot.expected_cost_eur > 0
            else 0.0
        )
        cod_eur = opt.cost_of_diversification_eur or 0.0
        cod_pct = opt.cost_of_diversification_pct or 0.0

        kpi1.metric(
            label="Expected Weekly Cost (EUR)",
            value=f"€{opt.expected_cost_eur:,.0f}",
            delta=f"{len(opt.contracted_carriers)} ADR carriers contracted",
            delta_color="off",
        )
        kpi2.metric(
            label="Savings vs. 100% Spot",
            value=f"€{savings_vs_spot:,.0f}",
            delta=f"{savings_pct:.1f}% lower ({spot.breach_count} spot breaches avoided)",
        )
        kpi3.metric(
            label="Cost of Diversification",
            value=f"€{cod_eur:,.0f}",
            delta=f"+{cod_pct:.2f}% vs. uncapped (100% share)",
            delta_color="off",
        )
        kpi4.metric(
            label="Solver Status / Time",
            value="Optimal",
            delta=f"HiGHS · {opt.solve_time_sec:.3f}s",
            delta_color="off",
        )
    else:
        kpi1.metric(
            label="Expected Weekly Cost (EUR)",
            value="Infeasible",
            delta=f"100% Spot ref: €{spot.expected_cost_eur:,.0f}",
            delta_color="off",
        )
        kpi2.metric(
            label="Savings vs. 100% Spot",
            value="N/A",
            delta=f"{spot.breach_count} spot-cap breaches in 100% Spot",
            delta_color="off",
        )
        kpi3.metric(
            label="Cost of Diversification",
            value="N/A",
            delta=f"Max share cap: {max_share_pct}%",
            delta_color="off",
        )
        kpi4.metric(
            label="Solver Status / Time",
            value="Infeasible",
            delta=f"HiGHS status {opt.status} · {opt.solve_time_sec:.3f}s",
            delta_color="inverse",
        )

    st.divider()

    # --- Two Interactive Plotly Charts ---
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.subheader("Strategy Cost Comparison Across Scenarios")
        st.plotly_chart(
            _build_strategy_cost_chart(bundle),
            width="stretch",
        )
        st.caption(
            f"Note: Cheapest Single-Carrier baseline ignores capacity/share limits "
            f"({single.violation_count} violations); 100% Spot incurs {spot.breach_count} spot-cap breaches."
        )

    with col_chart2:
        st.subheader("Weekly FTL Allocation Mix by Carrier & Lane")
        if opt.success and not opt.allocations_df.empty:
            view_options = ["Expected (Probability-Weighted)"] + list(VALID_SCENARIOS)
            selected_view = st.selectbox(
                "View Scenario",
                options=view_options,
                index=0,
                key="allocation_view_select",
            )
            st.plotly_chart(
                _build_allocation_mix_chart(bundle, selected_view),
                width="stretch",
            )
        else:
            st.info(
                "No feasible carrier allocation mix is available under the current slider settings. "
                "Adjust **Demand Surge (%)** or **Max Single-Carrier Share (%)** to inspect lane allocations."
            )

    st.divider()

    # --- Binding Constraints & Downloadable CSV ---
    col_bind, col_export = st.columns([2, 1])
    with col_bind:
        st.subheader("Binding Constraints Summary")
        if opt.success:
            if opt.binding_constraints:
                bc_df = pd.DataFrame(
                    [
                        {
                            "Type": bc.constraint_type,
                            "Scenario": bc.scenario_id,
                            "Entity": bc.entity,
                            "Used": round(bc.used, 1),
                            "Limit": round(bc.limit, 1),
                            "Detail": bc.message,
                        }
                        for bc in opt.binding_constraints
                    ]
                )
                st.dataframe(bc_df, width="stretch", hide_index=True)
            else:
                st.success("No lane, network, spot, share, or commitment constraints are binding.")
        else:
            st.info("Binding constraints are unavailable while the model is infeasible.")

    with col_export:
        st.subheader("Export & Carrier Summary")
        if opt.success and not opt.allocations_df.empty:
            csv_bytes = opt.allocations_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Optimal Allocations (CSV)",
                data=csv_bytes,
                file_name=f"carrier_mix_allocations_surge{demand_surge_pct:+d}_share{max_share_pct}.csv",
                mime="text/csv",
                width="stretch",
            )
            with st.expander("Carrier Utilization & Share Table", expanded=False):
                st.dataframe(opt.carrier_summary_df, width="stretch", hide_index=True)
        else:
            st.download_button(
                label="Download Optimal Allocations (CSV)",
                data=b"",
                file_name="carrier_mix_allocations_infeasible.csv",
                mime="text/csv",
                disabled=True,
                width="stretch",
            )

        with st.expander("ADR Compliance & Baseline Breaches", expanded=False):
            st.write(
                f"- **Disqualified non-compliant bids**: {len(bundle.dataset.disqualified_pairs)} "
                f"(UN 3480 ADR Class 9 enforced)"
            )
            st.write(f"- **100% Spot breaches**: {spot.breach_count}")
            st.write(
                f"- **Single-Carrier violations**: {single.violation_count} "
                f"({single.violation_counts_by_type})"
            )

    st.divider()

    # --- Executive Trade-Off Memo Section ---
    st.subheader("Executive Trade-Off Memo")
    scenario_sig = (demand_surge_pct, spot_spike_pct, max_share_pct)

    if demo_mode:
        memo_result: MemoResult = generate_executive_memo(bundle, live_ai=False)
        st.caption(f"Mode: **Demo Mode** · Source: `{memo_result.model_used}` · API calls: `0`")
        st.markdown(memo_result.memo_markdown)
    else:
        runs_used = int(st.session_state["live_ai_runs"])
        cap_reached = runs_used >= MAX_LIVE_AI_RUNS

        def _on_trigger_live_memo() -> None:
            current = int(st.session_state.get("live_ai_runs", 0))
            if current < MAX_LIVE_AI_RUNS:
                st.session_state["live_ai_runs"] = current + 1
                st.session_state["pending_live_memo_sig"] = scenario_sig

        btn_col, info_col = st.columns([1, 2])
        with btn_col:
            st.button(
                "Generate Live AI Executive Memo",
                type="primary",
                disabled=cap_reached,
                key="generate_live_memo_btn",
                on_click=_on_trigger_live_memo,
                width="stretch",
            )
        with info_col:
            if cap_reached:
                st.warning(
                    f"Session cap reached ({MAX_LIVE_AI_RUNS}/{MAX_LIVE_AI_RUNS} live AI runs used). "
                    "Switch to Demo Mode or start a new session."
                )
            else:
                st.caption(
                    f"Sends only compact HiGHS summary metrics to Gemini "
                    f"({MAX_LIVE_AI_RUNS - runs_used} of {MAX_LIVE_AI_RUNS} live runs remaining)."
                )

        if st.session_state.pop("pending_live_memo_sig", None) == scenario_sig:
            with st.spinner("Generating executive memo via Gemini fallback chain..."):
                live_result = generate_executive_memo(bundle, live_ai=True, api_key=api_key)
            st.session_state["live_memo_cache"][scenario_sig] = live_result

        cached_live: MemoResult | None = st.session_state["live_memo_cache"].get(scenario_sig)
        if cached_live is not None:
            st.caption(
                f"Mode: **{cached_live.mode}** · Model: `{cached_live.model_used}` · "
                f"Session runs used: `{st.session_state['live_ai_runs']}/{MAX_LIVE_AI_RUNS}`"
            )
            st.markdown(cached_live.memo_markdown)
            if cached_live.fallback_trace:
                with st.expander("Model Fallback Trace", expanded=False):
                    for step in cached_live.fallback_trace:
                        st.write(f"- {step}")
        else:
            preview_result = generate_executive_memo(bundle, live_ai=False)
            st.info(
                "Click **Generate Live AI Executive Memo** above to call Gemini for this slider configuration. "
                "Showing deterministic summary preview below:"
            )
            st.markdown(preview_result.memo_markdown)


if __name__ == "__main__":
    main()
