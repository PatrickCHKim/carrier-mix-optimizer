---
name: build-scenario-dashboard
description: Build an interactive Streamlit and Plotly dashboard in app.py with scenario sliders, baseline comparisons, CSV export, Demo Mode default, and session-capped Live AI Mode.
---

# Build Scenario Dashboard

- Build the interactive dashboard in `app.py` using Streamlit and Plotly with sidebar sliders for demand surge, spot-rate spike, and maximum single-carrier share.
- Display headline KPIs and Plotly charts comparing the optimal carrier mix against the 100% spot and lowest-rate single-carrier baselines across scenarios.
- Surface pre-solve validation alerts, solver feasibility status, and binding constraints directly in the UI whenever slider settings tighten the model.
- Provide a downloadable CSV of the optimal lane-by-carrier allocation table for downstream planner workflows.
- Default to **Demo Mode** on load and expose a toggle for **Live AI Mode** with a visible per-session call counter and hard cap, keeping API secrets out of source control.
