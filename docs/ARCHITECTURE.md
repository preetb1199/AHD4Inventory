# AHD4Inventory (AIPS) — System Architecture

## Overview
AHD4Inventory couples an outer **Evolution of Heuristics (EoH)** loop (`eoh/src/eoh/methods/eoh/eoh.py`) with an inner continuous parameter optimizer (`--external_opt`, SciPy / L-BFGS-B) and fast Numba-accelerated lost-sales trajectory simulation (`examples/inventory/evaluation/`).

## Pipeline Stages
1. **Population Initialization:** Warm-starts from classical heuristics (`base_stock.json`) and/or LLM-generated starter rules.
2. **LLM Evolutionary Operators:** Generates candidate ordering policies via crossover (`e1`, `e2`) and structural mutation (`m1`, `m2`) using versioned prompt templates (`v1`, `v2`).
3. **Inner Parameter Fitting:** Tunes scalar thresholds and pipeline weights via SciPy / L-BFGS-B so LLM generations focus on functional form rather than guessing numeric constants.
4. **Admissibility & Simulation Evaluation:** Enforces non-negative, finite ordering outputs and evaluates average holding + lost-sales cost across train/held-out demand trajectories.
5. **Reflection & Export:** Trajectory analyzers summarize stockout and excess-holding diagnostics to guide subsequent LLM mutations; `python_to_math/` supports symbolic inspection.
