# AHD4Inventory (AIPS) — Automated Design of Inventory Policy with Large Language Models

<p align="center">
  <strong>LLM-guided evolutionary program synthesis (EoH) with L-BFGS-B/SciPy parameter optimization, runtime safeguards, and trajectory reflection for lost-sales inventory control.</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.08071"><img src="https://img.shields.io/badge/arXiv-2609.08071-b31b1b.svg" alt="arXiv:2609.08071"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-167C80.svg" alt="MIT License"></a>
  <a href="https://www.preet-baxi.com/AHD4Inventory/"><img src="https://img.shields.io/badge/project%20webpage-live-3B6EA5.svg" alt="Project Webpage"></a>
</p>

<p align="center">
  <a href="https://www.preet-baxi.com/AHD4Inventory/">Project Webpage</a> &middot;
  <a href="docs/AIPS_RESEARCH_OVERVIEW.pdf">1-Page Research Overview (PDF)</a> &middot;
  <a href="docs/MATHEMATICS.md">Mathematical Foundations</a> &middot;
  <a href="docs/ARCHITECTURE.md">Architecture</a> &middot;
  <a href="#installation--quickstart">Quick Start</a> &middot;
  <a href="#citation">Citation</a>
</p>

---

## Abstract

Optimal ordering policies for single-product, lost-sales inventory systems with positive lead time $L$ suffer from the curse of dimensionality as the pipeline state vector grows. **AHD4Inventory** implements the **AIPS / Evolution of Heuristics (EoH)** framework that couples LLM-guided evolutionary program synthesis (`e1`/`e2` crossover, `m1`/`m2` mutation, `v1`/`v2` prompt templates) with inner continuous parameter optimization (L-BFGS-B / SciPy), runtime admissibility safeguards, Numba-accelerated evaluation, and trajectory-reflection analyzers.

> **Preprint Notice:** F. Yang, **P. Baxi**, Y. Zhang, S. Jasin, Y. Lei, M. Liu, and P. Pakiman (2026), *"Automated Design of Inventory Policy with Large Language Models: An Exploratory Study,"* [`arXiv:2609.08071`](https://arxiv.org/abs/2609.08071) (under review at *Management Science*).

---

## Research at a Glance (`arXiv:2609.08071`)

| Metric | Reported Preprint Result |
|---|---|
| **Policy Proposals Generated** | **`~30,000`** across `30` lost-sales inventory instances |
| **In-Distribution Cost Reduction** | **`30.0%` mean** (up to **`72.7%`** peak) vs. optimized base-stock benchmarks |
| **OOD Generalization (`10,064` Unseen Regimes)** | **`21.75%–22.60%`** cost savings after continuous parameter reoptimization |
| **Budget-Constrained Synthesis** | **`~42%`** cost reduction at **`~$0.10`** in LLM API spend per run |

---

## Architecture & Figures

All public figures below are regenerated offline (`$0.00` API) via `python3 scripts/regenerate_public_figures.py`:

### End-to-End Evolutionary Synthesis Pipeline
![AHD4Inventory AIPS Architecture](docs/figures/fig01_architecture_pipeline.png)
*([SVG](docs/figures/svg/fig01_architecture_pipeline.svg) · [PDF](docs/figures/pdf/fig01_architecture_pipeline.pdf))*

### Verified Preprint Headline Benchmarks & Generalization Scale
![AIPS Preprint Headline Results](docs/figures/fig02_aips_headline_benchmarks.png)
*([SVG](docs/figures/svg/fig02_aips_headline_benchmarks.svg) · [PDF](docs/figures/pdf/fig02_aips_headline_benchmarks.pdf))*

### Lost-Sales Lead-Time Dynamics & Penalty Sensitivity (Offline Simulation)
![Lost-Sales Lead-Time Simulation](docs/figures/fig03_lost_sales_leadtime_simulation.png)
*([SVG](docs/figures/svg/fig03_lost_sales_leadtime_simulation.svg) · [PDF](docs/figures/pdf/fig03_lost_sales_leadtime_simulation.pdf)) · See also [Figure 4: Penalty Ratio Sensitivity](docs/figures/fig04_penalty_ratio_sensitivity.png).*

---

## Installation & Quickstart

```bash
git clone https://github.com/preetb1199/AHD4Inventory.git
cd AHD4Inventory
python3 -m venv .venv && source .venv/bin/activate
cd eoh && pip install -e . && cd ..

# 1. Deterministically regenerate all 4 public figures ($0.00 API)
python3 scripts/regenerate_public_figures.py

# 2. Generate synthetic demand train/test trajectories
python3 examples/inventory/evaluation/gen_data.py

# 3. Launch LLM-guided evolutionary heuristic search
python3 examples/inventory/runEoH.py \
  --llm_api_endpoint <ENDPOINT> --llm_api_key <API_KEY> --llm_model <MODEL> \
  --operator e1 e2 m2 --exp_continue_path base_stock.json --exp_use_continue 1 \
  --ec_pop_size 4 --ec_n_pop 10 --dist normal_std30_L6_c1_5 --n_train 50 --n_horizon 50
```

## Documentation & Repository Layout

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Evolutionary loop, inner optimizer interface, and safety guards.
- **[docs/MATHEMATICS.md](docs/MATHEMATICS.md)** — Lost-sales MDP dynamics, critical fractiles, and benchmark heuristics.
- **[docs/inventory.md](docs/inventory.md)** & **[docs/inventory2.md](docs/inventory2.md)** — Task guides and reflection parameters.
- `eoh/` — Core Evolution of Heuristics package.
- `examples/inventory/`, `examples/inventory2/` — Training, data generation (`gen_data.py`), and batch evaluation (`autoEval.py`).
- `python_to_math/` — Symbolic conversion and inspection utilities.

## Citation

```bibtex
@misc{yang2026automated,
  title         = {Automated Design of Inventory Policy with Large Language Models: An Exploratory Study},
  author        = {Yang, Fenghua and Baxi, Preet and Zhang, Yi and Jasin, Stefanus and Lei, Yanzhe and Liu, Mo and Pakiman, Parshan},
  year          = {2026},
  eprint        = {2609.08071},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  note          = {Preprint, under review at Management Science}
}
```

## License

Released under the **MIT License** ([`LICENSE`](LICENSE)).
