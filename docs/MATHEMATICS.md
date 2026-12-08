# AHD4Inventory (AIPS) — Mathematical Foundations

## 1. Discrete-Time Lost-Sales Inventory System
Consider a single-product periodic-review inventory system with deterministic replenishment lead time $L \ge 1$, unit holding cost $h > 0$, unit lost-sales penalty $p > 0$, and i.i.d. nonnegative demand $D_t$.

At period $t$, let $I_t \ge 0$ denote on-hand inventory before order arrival, and let $\mathbf{q}_t = (q_{t-L}, \dots, q_{t-1}) \in \mathbb{R}_{\ge 0}^L$ denote the pipeline of outstanding orders.

1. Order $q_{t-L}$ arrives: available inventory is $I_t + q_{t-L}$.
2. Ordering policy $\pi$ selects $q_t = \pi(I_t, \mathbf{q}_t) \ge 0$ arriving at period $t + L$.
3. Demand $D_t$ is realized, sales are $\min(I_t + q_{t-L}, D_t)$, and unmet demand $(D_t - I_t - q_{t-L})^+$ is lost:
   $$I_{t+1} = (I_t + q_{t-L} - D_t)^+.$$
4. Single-period cost is:
   $$C_t = h (I_t + q_{t-L} - D_t)^+ + p (D_t - I_t - q_{t-L})^+.$$

## 2. Curse of Dimensionality & Structural Benchmarks
Because unmet demand is lost rather than backlogged, total inventory position $I_t + \sum_{k=1}^{L} q_{t-k}$ is **not** a sufficient statistic for $L \ge 1$. The exact Bellman state dimension is $L + 1$, rendering tabular dynamic programming intractable for moderate-to-large $L$.

Classical benchmarks evaluated in AHD4Inventory include:
- **Base-Stock Policy:** $q_t = \max\left(0,\, S - I_t - \sum_{k=1}^{L-1} q_{t-k}\right)$.
- **Capped Base-Stock Policy:** $q_t = \min\left(r,\, \max\left(0,\, S - I_t - \sum_{k=1}^{L-1} q_{t-k}\right)\right)$.
- **AIPS / EoH Synthesized Policies:** General nonlinear functions of $(I_t, \mathbf{q}_t)$ discovered by LLM program synthesis with inner continuous parameter optimization over scalar constants $\theta$.
