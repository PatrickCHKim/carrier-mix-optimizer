---
name: ingest-lanes-and-rates
description: Load and validate lane demand scenarios, carrier contract vs. spot rates, capacity caps, minimum volume commitments, and compliance attributes from CSV files in data/.
---

# Ingest Lanes and Rates

- Load lane definitions, demand scenarios (with scenario probabilities), and carrier rate cards from CSV files under `data/`.
- Enforce required schema columns and numeric types for contract rates, spot rates, carrier capacity caps, and minimum volume commitments.
- Parse and normalize compliance attributes (e.g., `standard`, `temperature_controlled`, `dangerous_goods`) on both lanes and carriers so eligibility checks are deterministic.
- Reject or flag malformed rows, negative rates/volumes, duplicate lane-carrier keys, and scenario probabilities that do not sum to 1.0.
- Return clean, typed dataframes or structured records in `src/` ready for validation, baselining, and optimization.
