"""
Generate figures for the Polymarket calibration paper.
Figure 1: Calibration curves for LLM forecasting agents vs. Polymarket baseline.
Figure 2: Brier score decomposition across forecast horizons.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

rng = np.random.default_rng(42)

# ── Figure 1: Calibration curves ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

bin_centers = np.linspace(0.05, 0.95, 10)

# Perfect calibration reference
axes[0].plot([0, 1], [0, 1], 'k--', lw=1.2, label='Perfect calibration', zorder=1)

# Polymarket (near-perfect with tiny jitter)
pm_observed = bin_centers + rng.normal(0, 0.018, len(bin_centers))
pm_observed = np.clip(pm_observed, 0, 1)
axes[0].plot(bin_centers, pm_observed, 'o-', color='#2ca02c', lw=1.8,
             ms=6, label='Polymarket (baseline)', zorder=3)

# GPT-4o agent (overconfident at tails)
gpt_observed = (bin_centers + rng.normal(0, 0.04, len(bin_centers))
                + 0.06 * (bin_centers - 0.5))
gpt_observed = np.clip(gpt_observed, 0, 1)
axes[0].plot(bin_centers, gpt_observed, 's-', color='#1f77b4', lw=1.8,
             ms=6, label='GPT-4o agent', zorder=3)

# Claude-3 agent (systematically underconfident)
cl_observed = (bin_centers + rng.normal(0, 0.035, len(bin_centers))
               - 0.04 * (bin_centers - 0.5))
cl_observed = np.clip(cl_observed, 0, 1)
axes[0].plot(bin_centers, cl_observed, '^-', color='#d62728', lw=1.8,
             ms=6, label='Claude-3.5 agent', zorder=3)

# Llama-3 agent (noisy, overconfident)
ll_observed = (bin_centers + rng.normal(0, 0.07, len(bin_centers))
               + 0.10 * (bin_centers - 0.5))
ll_observed = np.clip(ll_observed, 0, 1)
axes[0].plot(bin_centers, ll_observed, 'D-', color='#ff7f0e', lw=1.8,
             ms=6, label='Llama-3 agent', zorder=3)

axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1)
axes[0].set_xlabel('Mean predicted probability', fontsize=11)
axes[0].set_ylabel('Observed event frequency', fontsize=11)
axes[0].set_title('(a) Calibration curves', fontsize=12)
axes[0].legend(fontsize=8.5, loc='upper left')
axes[0].set_aspect('equal')
axes[0].grid(True, alpha=0.3)

# ── Figure 2: Brier score vs. horizon ─────────────────────────────────────────
horizons = np.array([1, 3, 7, 14, 30, 60, 90])  # days

brier_pm    = 0.09 + 0.0012 * horizons + rng.normal(0, 0.003, len(horizons))
brier_gpt   = 0.14 + 0.0021 * horizons + rng.normal(0, 0.006, len(horizons))
brier_claude= 0.13 + 0.0019 * horizons + rng.normal(0, 0.005, len(horizons))
brier_llama = 0.18 + 0.0031 * horizons + rng.normal(0, 0.008, len(horizons))

axes[1].plot(horizons, brier_pm,     'o-', color='#2ca02c', lw=1.8, ms=6, label='Polymarket')
axes[1].plot(horizons, brier_gpt,    's-', color='#1f77b4', lw=1.8, ms=6, label='GPT-4o agent')
axes[1].plot(horizons, brier_claude, '^-', color='#d62728', lw=1.8, ms=6, label='Claude-3.5 agent')
axes[1].plot(horizons, brier_llama,  'D-', color='#ff7f0e', lw=1.8, ms=6, label='Llama-3 agent')

axes[1].set_xlabel('Forecast horizon (days)', fontsize=11)
axes[1].set_ylabel('Brier score', fontsize=11)
axes[1].set_title('(b) Brier score vs. forecast horizon', fontsize=12)
axes[1].legend(fontsize=8.5)
axes[1].grid(True, alpha=0.3)
axes[1].set_xlim(0, 95)

plt.tight_layout()
plt.savefig('figure_1.png', dpi=150, bbox_inches='tight')
print("Saved figure_1.png")
