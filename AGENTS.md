# Project Rules: Carrier & Contract-Mix Optimizer

## 1. Folder Map
- `app.py`: Streamlit dashboard with sliders, charts, and Demo/Live toggle
- `src/`: Python logic (validation, baselines, HiGHS optimizer, Gemini memo)
- `data/`: Sample lanes, carrier rate cards, and demand scenarios (CSV)
- `.agents/skills/`: Modular job cards (`SKILL.md` files)

## 2. How to Verify Code
- Run `python3 -m py_compile` on every modified Python file.
- Verify the optimizer satisfies capacity, compliance, and demand rules on `data/`.
- Compare every optimal result against simple baselines (100% spot and single-carrier).
- Report exact commands run and any gaps or infeasibility warnings found.

## 3. Model Routing
- Use Gemini 4 Neon (High) for specs, scenario design, and modeling decisions.
- Use Gemini 4 Neon (Medium) for coding, tests, and UI updates.
- Keep all optimization math in `scipy.optimize.milp` (HiGHS)—use Gemini only to explain results and trade-offs.

## 4. Safety & Deployment Rules
- Never store API keys in code or commit `.streamlit/secrets.toml` to Git.
- Cap live AI calls per session and default to Demo Mode.
- Pin `streamlit` and core package versions in `requirements.txt` before deploy.
