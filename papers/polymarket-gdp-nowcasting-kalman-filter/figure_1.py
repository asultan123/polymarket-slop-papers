"""Generates figure_1.png — fake GDP nowcast vs actual comparison plot."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(42)

quarters = np.arange(2018.0, 2024.5, 0.25)
n = len(quarters)

# "Actual" GDP growth: slow rise, COVID crash, bounce, normalisation
actual = np.array([
    2.3, 2.5, 2.1, 2.6,   # 2018
    2.9, 2.7, 3.0, 2.8,   # 2019
   -1.3,-9.1,-2.9, 4.3,   # 2020 COVID
    6.3, 6.7, 2.3, 7.0,   # 2021
    6.9,-1.6,-0.6, 3.2,   # 2022
    2.6, 2.1, 4.9, 3.4,   # 2023
    1.6, 3.0               # 2024 Q1-Q2
])

# Kalman nowcast: tracks actual closely but with tiny systematic offset
noise = rng.normal(0, 0.18, n)
drift = np.sin(np.linspace(0, 2.1, n)) * 0.22
kalman = actual + noise + drift

# Naive baseline: AR(1) with more error
ar_noise = rng.normal(0, 0.71, n)
ar_baseline = actual + ar_noise + rng.normal(0, 0.4, n)

fig, ax = plt.subplots(figsize=(6.5, 3.2))

ax.plot(quarters, actual, color='#1a1a2e', lw=1.8, label='BEA Advance Estimate', zorder=3)
ax.plot(quarters, kalman, color='#e94560', lw=1.5, linestyle='--',
        label='Polymarket-Kalman (ours)', zorder=4)
ax.plot(quarters, ar_baseline, color='#8888aa', lw=1.0, linestyle=':',
        label='AR(2) baseline', zorder=2, alpha=0.85)

ax.fill_between(quarters,
                kalman - 0.55, kalman + 0.55,
                color='#e94560', alpha=0.12, zorder=1)

ax.axhline(0, color='black', lw=0.6, alpha=0.4)
ax.axvspan(2020.0, 2020.75, color='#cccccc', alpha=0.35, label='COVID recession')

ax.set_xlabel('Quarter', fontsize=9)
ax.set_ylabel('GDP Growth (% annualised)', fontsize=9)
ax.set_title('Real-time GDP Nowcast: Polymarket-Kalman vs Baselines', fontsize=10, pad=8)
ax.legend(fontsize=7.5, loc='upper right', framealpha=0.9)
ax.set_xlim(2018, 2024.25)
ax.tick_params(labelsize=8)

fig.tight_layout()
fig.savefig('figure_1.png', dpi=150, bbox_inches='tight')
print("Saved figure_1.png")
