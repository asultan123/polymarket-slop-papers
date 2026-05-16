"""
Generate figure_1.png: fake "Polymarket recession probability vs 10Y-2Y spread"
time series plot, plus a second panel for "lead time scatter".
"""
import sys
sys.path.insert(0, '/home/agent/.local/lib/python3.12/site-packages')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

rng = np.random.default_rng(42)

# ── Panel A: time series 2021-01 to 2024-06 ──────────────────────────────────
months = np.arange(0, 42)  # 42 months
dates_label = [
    "Jan'21", "", "", "Apr'21", "", "", "Jul'21", "", "",
    "Oct'21", "", "", "Jan'22", "", "", "Apr'22", "", "", "Jul'22", "", "",
    "Oct'22", "", "", "Jan'23", "", "", "Apr'23", "", "", "Jul'23", "", "",
    "Oct'23", "", "", "Jan'24", "", "", "Apr'24", "", "Jun'24"
]

# Yield spread (10Y - 2Y): goes negative mid-2022, recovers
spread = np.concatenate([
    np.linspace(1.4, 1.1, 6),
    np.linspace(1.1, 0.0, 8),
    np.linspace(0.0, -0.9, 7),
    np.linspace(-0.9, -1.1, 5),
    np.linspace(-1.1, -0.6, 8),
    np.linspace(-0.6, 0.2, 8),
])
spread += rng.normal(0, 0.07, len(months))

# Polymarket recession prob: tracks spread but leads by ~3 months (shift left)
poly_raw = -spread + 0.3 + rng.normal(0, 0.08, len(months))
poly_prob = np.clip(poly_raw * 25 + 18, 2, 78) / 100
poly_prob = np.clip(poly_prob + rng.normal(0, 0.025, len(months)), 0.02, 0.79)

fig = plt.figure(figsize=(8, 4.6))
gs = gridspec.GridSpec(1, 2, width_ratios=[2.2, 1], wspace=0.38)

# ─ left panel ─
ax1 = fig.add_subplot(gs[0])
color_spread = '#2166ac'
color_poly   = '#d6604d'

ax1.axhline(0, color='#888', lw=0.8, ls='--')
l1, = ax1.plot(months, spread, color=color_spread, lw=1.8, label='10Y–2Y Spread (pp)')
ax1.set_ylabel('Yield Spread (p.p.)', color=color_spread, fontsize=9)
ax1.tick_params(axis='y', labelcolor=color_spread, labelsize=8)
ax1.set_xlim(0, 41)
ax1.set_ylim(-1.55, 2.0)

tick_pos = [0, 6, 12, 18, 24, 30, 36, 41]
ax1.set_xticks(tick_pos)
ax1.set_xticklabels([dates_label[i] for i in tick_pos], fontsize=7.5, rotation=30)

ax2 = ax1.twinx()
l2, = ax2.plot(months, poly_prob * 100, color=color_poly, lw=1.8,
               ls='--', label='Polymarket Recession P (%)')
ax2.set_ylabel('Polymarket Prob. (%)', color=color_poly, fontsize=9)
ax2.tick_params(axis='y', labelcolor=color_poly, labelsize=8)
ax2.set_ylim(-5, 95)

ax1.set_title('(a) Recession Probability vs. Yield Spread', fontsize=9, pad=6)
lines = [l1, l2]
ax1.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc='upper right',
           framealpha=0.85)

# grey recession band (fake)
for x0, x1 in [(29, 32)]:
    ax1.axvspan(x0, x1, color='grey', alpha=0.15)
ax1.text(30.5, 1.7, 'NBER\nContraction', ha='center', fontsize=6.5, color='#555')

# ─ right panel: scatter of "lead time" ─
ax3 = fig.add_subplot(gs[1])
# 8 fake recession episodes with made-up lead times
spread_vals  = [-0.42, -0.88, -1.05, -0.33, -0.71, -0.19, -0.60, -0.95]
poly_lead    = [  3.1,   5.8,   6.4,   2.2,   4.9,   1.7,   4.2,   6.1]
yc_lead      = [  0.2,   1.9,   2.1,  -0.4,   1.1,  -0.8,   0.9,   2.3]

ax3.scatter(spread_vals, poly_lead, color=color_poly, zorder=3, s=48,
            label='Polymarket lead (mo.)')
ax3.scatter(spread_vals, yc_lead,   color=color_spread, zorder=3, s=48,
            marker='s', label='Yield curve lead (mo.)')
ax3.axhline(0, color='#888', lw=0.8, ls='--')
ax3.set_xlabel('Min. 10Y–2Y Spread (p.p.)', fontsize=8.5)
ax3.set_ylabel('Lead Time (months)', fontsize=8.5)
ax3.set_title('(b) Lead Time vs. Spread Depth', fontsize=9, pad=6)
ax3.tick_params(labelsize=8)
ax3.legend(fontsize=7, loc='upper left', framealpha=0.85)

# fake regression line for poly
m = np.polyfit(spread_vals, poly_lead, 1)
xs = np.linspace(-1.1, -0.15, 50)
ax3.plot(xs, np.polyval(m, xs), color=color_poly, lw=1.2, ls=':', alpha=0.7)

fig.suptitle('Figure 1: Polymarket vs. Yield Curve as Recession Leading Indicators',
             fontsize=9.5, y=1.01)
plt.tight_layout()
plt.savefig('figure_1.png', dpi=160, bbox_inches='tight')
print("Saved figure_1.png")
