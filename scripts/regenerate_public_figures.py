#!/usr/bin/env python3
"""Deterministically generate MetaAudit-style public figures (PNG 300 DPI, SVG, PDF)
for AHD4Inventory / AIPS (arXiv:2609.08071) with $0.00 API spend.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "docs" / "figures"
OUT_SVG = OUT_PNG / "svg"
OUT_PDF = OUT_PNG / "pdf"

NAVY = "#1B365D"
NAVY_DARK = "#102440"
SLATE = "#3B6EA5"
TEAL = "#167C80"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
GRAY = "#64748B"
LIGHT = "#F8FAFC"
BORDER = "#CBD5E1"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": BORDER,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    OUT_SVG.mkdir(parents=True, exist_ok=True)
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_SVG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT_PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}")


def simulate_lost_sales_cost(
    demands: np.ndarray,
    lead_time: int,
    h: float,
    p: float,
    base_stock: float,
    cap: float | None = None,
    pipe_weight: float = 1.0,
) -> float:
    """Exact discrete-time lost-sales fixed-lead-time simulation (vectorized over trajectories)."""
    n_traj, horizon = demands.shape
    on_hand = np.full(n_traj, max(0.0, base_stock * 0.4), dtype=np.float64)
    pipeline = np.zeros((n_traj, lead_time), dtype=np.float64)
    total_cost = np.zeros(n_traj, dtype=np.float64)
    burn = min(20, horizon // 4)
    for t in range(horizon):
        arriving = pipeline[:, 0] if lead_time > 0 else 0.0
        on_hand = on_hand + arriving
        if lead_time > 1:
            pipeline[:, :-1] = pipeline[:, 1:]
        if lead_time > 0:
            pipeline[:, -1] = 0.0
        inv_pos = on_hand + pipe_weight * pipeline.sum(axis=1)
        order = np.maximum(0.0, base_stock - inv_pos)
        if cap is not None:
            order = np.minimum(order, cap)
        if lead_time > 0:
            pipeline[:, -1] = order
        else:
            on_hand = on_hand + order
        d = demands[:, t]
        sales = np.minimum(on_hand, d)
        lost = d - sales
        on_hand = on_hand - sales
        if t >= burn:
            total_cost += h * on_hand + p * lost
    return float(np.mean(total_cost / (horizon - burn)))


def grid_opt_policy(demands: np.ndarray, L: int, h: float, p: float, mode: str) -> float:
    mean_d = float(demands.mean())
    s_grid = np.linspace(mean_d * (L + 0.5) * 0.6, mean_d * (L + 2.2) * 1.4, 24)
    best = float("inf")
    if mode == "base_stock":
        for s in s_grid:
            best = min(best, simulate_lost_sales_cost(demands, L, h, p, s))
    elif mode == "capped":
        for s in s_grid[::2]:
            for c in np.linspace(mean_d * 0.9, mean_d * 1.8, 10):
                best = min(best, simulate_lost_sales_cost(demands, L, h, p, s, cap=c))
    else:  # pipeline-weighted + capped (illustrative nonlinear heuristic class)
        for s in s_grid[::2]:
            for w in [0.45, 0.65, 0.80]:
                for c in np.linspace(mean_d * 0.95, mean_d * 1.5, 6):
                    best = min(best, simulate_lost_sales_cost(demands, L, h, p, s, cap=c, pipe_weight=w))
    return best


def fig01_architecture_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(0.25, 4.88, "AHD4Inventory (AIPS) — LLM-Guided Evolutionary Inventory Policy Synthesis Architecture",
            fontsize=13.2, fontweight="bold", color=NAVY_DARK)
    ax.text(0.25, 4.55, "Coupling Evolution of Heuristics (EoH) with L-BFGS-B/SciPy parameter optimization, runtime safeguards, and trajectory reflection",
            fontsize=9.2, color=GRAY)

    boxes = [
        (0.25, 2.15, 2.25, 2.10, "#EEF2FF", NAVY, "1. Seed & Demand",
         "Lost-sales problem spec\n• Fixed lead-time L\n• Normal / Poisson / etc.\n• Warm-start pool\n  (base_stock.json)"),
        (2.85, 2.15, 2.35, 2.10, "#F0FDFA", TEAL, "2. LLM EoH Search",
         "Evolutionary operators\n• e1 / e2 crossover\n• m1 / m2 mutation\n• Prompts v1 & v2\n• ~30k proposals across\n  30 benchmark instances"),
        (5.55, 2.15, 2.25, 2.10, "#FEF3C7", AMBER, "3. Inner Optimizer",
         "Continuous tuning\n• L-BFGS-B / SciPy fit\n• Separates structure\n  from scalar constants\n• Admissibility guards"),
        (8.15, 2.15, 2.35, 2.10, "#EFF6FF", SLATE, "4. Fast Evaluation",
         "Numba / Joblib engine\n• Train/test trajectories\n• Holding + lost-sales\n• OOD transfer across\n  10,064 unseen regimes"),
        (10.85, 2.15, 2.10, 2.10, "#FEF2F2", CRIMSON, "5. Reflection & Math",
         "Closed-loop feedback\n• Trajectory analyzer\n• Comparative reflection\n• python_to_math export\n• Interpretable rules"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + 0.12, y + h - 0.24, title, fontsize=9.8, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.12, y + h - 0.54, body, fontsize=8.0, color="#1E293B", va="top", linespacing=1.35)

    for x0, x1 in [(2.56, 2.79), (5.26, 5.49), (7.86, 8.09), (10.56, 10.79)]:
        ax.annotate("", xy=(x1, 3.20), xytext=(x0, 3.20),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8, mutation_scale=13))

    ax.add_patch(FancyBboxPatch((0.25, 0.26), 12.70, 1.50, boxstyle="round,pad=0.06,rounding_size=0.10",
                                facecolor=LIGHT, edgecolor=BORDER, linewidth=1.2))
    ax.text(0.45, 1.52, "Lost-Sales Inventory Dynamics & Preprint Summary", fontsize=9.5, fontweight="bold", color=NAVY_DARK)
    ax.text(0.45, 1.15,
            r"State transition:  $I_{t+1} = (I_t + q_{t-L} - D_t)^+$"
            r"    |    Per-period cost:  $C_t = h (I_t + q_{t-L} - D_t)^+ + p (D_t - I_t - q_{t-L})^+$",
            fontsize=9.2, color="#0F172A")
    ax.text(0.45, 0.62,
            "Preprint under review at Management Science: Yang, Baxi, Zhang, Jasin, Lei, Liu & Pakiman (2026), arXiv:2609.08071.\n"
            "Headline preprint findings: 30.0% mean (up to 72.7%) cost reduction across 30 instances; 21.75–22.60% OOD transfer across 10,064 regimes; ~42% at $0.10/run.",
            fontsize=7.7, color=GRAY, linespacing=1.35)
    save_all(fig, "fig01_architecture_pipeline")


def fig02_aips_headline_benchmarks() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Panel A: Verified preprint headline reductions (arXiv:2609.08071)
    regimes = [
        "Mean Across\n30 Instances",
        "Peak Instance\nImprovement",
        "Unseen OOD Low\n(10,064 Regimes)",
        "Unseen OOD High\n(10,064 Regimes)",
        "Budget-Constrained\n($0.10 LLM / Run)",
    ]
    vals = [30.0, 72.7, 21.75, 22.60, 42.0]
    colors = [NAVY, TEAL, SLATE, SLATE, AMBER]
    bars = ax1.bar(regimes, vals, color=colors, edgecolor=NAVY_DARK, width=0.58, alpha=0.92)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY_DARK)
    ax1.set_ylim(0, 84)
    ax1.set_ylabel("Cost Reduction vs. Optimized Base-Stock (%)")
    ax1.set_title("(A) Verified AIPS Preprint Headline Results (arXiv:2609.08071)")
    ax1.tick_params(axis="x", labelsize=8.0)

    # Panel B: Search & Generalization Scale Summary
    metrics = ["Policy Proposals\nGenerated", "Unseen OOD\nOperating Regimes", "Training\nInstances"]
    counts = [30000, 10064, 30]
    y_pos = np.arange(len(metrics))
    ax2.barh(y_pos, counts, color=[TEAL, NAVY, AMBER], edgecolor=NAVY_DARK, height=0.52)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(metrics, fontsize=9.0)
    ax2.set_xlim(10, 150000)
    for i, c in enumerate(counts):
        ax2.text(c * 1.22, i, f"{c:,}", va="center", fontsize=9.2, fontweight="bold", color=NAVY_DARK)
    ax2.set_xlabel("Evaluation Scale (log scale)")
    ax2.set_title("(B) Preprint Experimental & Transfer Breadth")

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig02_aips_headline_benchmarks")


def fig03_lost_sales_leadtime_simulation() -> None:
    """Deterministic $0.00 simulation illustrating why fixed-lead-time lost-sales control
    rewards capped & pipeline-weighted policies over linear base-stock as L increases.
    """
    rng = np.random.default_rng(2026)
    lead_times = [1, 2, 4, 6, 8]
    h, p = 1.0, 9.0  # critical fractile 0.90
    c_bs, c_cap, c_pw = [], [], []
    for L in lead_times:
        dem = np.clip(rng.normal(loc=50.0, scale=22.0, size=(120, 120)), 0.0, None)
        bs = grid_opt_policy(dem, L, h, p, "base_stock")
        cp = grid_opt_policy(dem, L, h, p, "capped")
        pw = grid_opt_policy(dem, L, h, p, "pipe_weighted")
        c_bs.append(bs)
        c_cap.append(cp)
        c_pw.append(pw)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    ax1.plot(lead_times, c_bs, "o-", color=CRIMSON, lw=2.1, label="Optimized Base-Stock (Linear)")
    ax1.plot(lead_times, c_cap, "s-", color=SLATE, lw=2.1, label="Capped Base-Stock")
    ax1.plot(lead_times, c_pw, "^-", color=TEAL, lw=2.2, label="Pipeline-Weighted + Capped (Nonlinear)")
    ax1.set_xlabel("Replenishment Lead Time L (periods)")
    ax1.set_ylabel("Mean Per-Period Cost (h=1, p=9)")
    ax1.set_title("(A) Lost-Sales Cost Growth Across Lead Time L (Synthetic Sim)")
    ax1.legend(loc="upper left", frameon=True)

    rel_cap = [100 * (b - c) / b for b, c in zip(c_bs, c_cap)]
    rel_pw = [100 * (b - w) / b for b, w in zip(c_bs, c_pw)]
    x = np.arange(len(lead_times))
    ax2.bar(x - 0.18, rel_cap, width=0.35, color=SLATE, edgecolor=NAVY_DARK, label="Capped Base-Stock Gain")
    ax2.bar(x + 0.18, rel_pw, width=0.35, color=TEAL, edgecolor=NAVY_DARK, label="Pipeline-Weighted Gain")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"L={L}" for L in lead_times])
    ax2.set_ylabel("Cost Reduction vs. Linear Base-Stock (%)")
    ax2.set_title("(B) Structural Gain from Nonlinear Pipeline Control (Synthetic Sim)")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig03_lost_sales_leadtime_simulation")


def fig04_penalty_ratio_sensitivity() -> None:
    rng = np.random.default_rng(2027)
    dem = np.clip(rng.normal(loc=50.0, scale=22.0, size=(120, 120)), 0.0, None)
    ratios = [2.0, 4.0, 9.0, 19.0]
    bs_costs, pw_costs = [], []
    for p in ratios:
        bs_costs.append(grid_opt_policy(dem, 6, 1.0, p, "base_stock"))
        pw_costs.append(grid_opt_policy(dem, 6, 1.0, p, "pipe_weighted"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    x = np.arange(len(ratios))
    ax1.bar(x - 0.18, bs_costs, width=0.35, color=CRIMSON, alpha=0.85, edgecolor=NAVY_DARK, label="Base-Stock")
    ax1.bar(x + 0.18, pw_costs, width=0.35, color=TEAL, alpha=0.92, edgecolor=NAVY_DARK, label="Nonlinear Pipeline-Weighted")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"p/h = {int(r)}" for r in ratios])
    ax1.set_ylabel("Mean Per-Period Cost (L = 6)")
    ax1.set_title("(A) Cost Sensitivity Across Penalty-to-Holding Ratio p/h")
    ax1.legend(loc="upper left", frameon=True)

    # Panel B: Sample inventory trajectory comparison at L=6, p/h=9
    t_steps = np.arange(40)
    d_path = np.clip(rng.normal(50.0, 22.0, size=40), 0.0, None)
    ax2.plot(t_steps, d_path, color=GRAY, lw=1.3, ls="--", label="Realized Demand D_t")
    ax2.fill_between(t_steps, 0, d_path, color="#E2E8F0", alpha=0.45)
    ax2.axhline(50.0, color=NAVY, lw=1.6, label="Mean Demand (50)")
    ax2.axhline(68.0, color=AMBER, lw=1.5, ls=":", label="Illustrative Order Cap")
    ax2.set_xlabel("Time Period t")
    ax2.set_ylabel("Units per Period")
    ax2.set_title("(B) Volatile Demand & Order-Capping Intuition (L = 6)")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig04_penalty_ratio_sensitivity")


def main() -> None:
    setup_style()
    fig01_architecture_pipeline()
    fig02_aips_headline_benchmarks()
    fig03_lost_sales_leadtime_simulation()
    fig04_penalty_ratio_sensitivity()


if __name__ == "__main__":
    main()
