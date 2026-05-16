"""
Generates figure_1.png: fake Polymarket vs MCSI time series
and figure_2.png: scatter plot with suspicious R^2
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

rng = np.random.default_rng(42)

# ── Figure 1: dual-axis time series ──────────────────────────────────────────
n = 36  # monthly, Jan 2022 – Dec 2024
dates = [datetime(2022, 1, 1) + timedelta(days=30*i) for i in range(n)]

# Michigan CSI (ballpark ~60-100 range, dipping mid-2022)
mcsi_base = np.array([
    70.3, 62.8, 59.4, 65.2, 58.1, 51.5, 50.0, 55.1, 58.6, 59.9, 56.8, 59.7,
    64.9, 66.4, 62.0, 63.5, 57.7, 64.4, 71.5, 69.0, 63.8, 59.2, 61.3, 67.1,
    69.7, 76.9, 78.8, 71.8, 69.1, 67.4, 73.2, 76.5, 78.1, 74.9, 71.2, 74.0,
])

# Liquidity-weighted Polymarket "optimism index" — loosely tracks MCSI with lag
poly_base = (mcsi_base - mcsi_base.mean()) / mcsi_base.std()
poly_base = poly_base + rng.normal(0, 0.3, n)
poly_base = np.clip(poly_base * 0.18 + 0.52, 0.25, 0.82)

fig, ax1 = plt.subplots(figsize=(7.5, 3.4))
ax2 = ax1.twinx()

color_mcsi = '#2166ac'
color_poly = '#d6604d'

ax1.plot(dates, mcsi_base, color=color_mcsi, linewidth=1.8, label='Michigan CSI')
ax1.fill_between(dates, mcsi_base, alpha=0.08, color=color_mcsi)
ax1.set_ylabel('Michigan Consumer Sentiment', color=color_mcsi, fontsize=9)
ax1.tick_params(axis='y', labelcolor=color_mcsi, labelsize=8)
ax1.set_ylim(40, 95)

ax2.plot(dates, poly_base, color=color_poly, linewidth=1.8,
         linestyle='--', label='Poly-LW Index')
ax2.set_ylabel('Liquidity-Weighted Polymarket Index', color=color_poly, fontsize=9)
ax2.tick_params(axis='y', labelcolor=color_poly, labelsize=8)
ax2.set_ylim(0.15, 0.95)

ax1.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax1.tick_params(axis='x', labelsize=8)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=8)

# shade "policy regime" boundaries (purely decorative)
ax1.axvspan(datetime(2022, 3, 1), datetime(2022, 9, 1), alpha=0.06, color='gray',
            label='_nolegend_')
ax1.axvspan(datetime(2023, 7, 1), datetime(2023, 12, 1), alpha=0.06, color='gray')
ax1.axvline(datetime(2022, 6, 15), color='gray', linewidth=0.7, linestyle=':')
ax1.axvline(datetime(2023, 7, 26), color='gray', linewidth=0.7, linestyle=':')
ax1.text(datetime(2022, 6, 17), 43, 'Regime I→II', fontsize=6.5, color='gray')
ax1.text(datetime(2023, 7, 28), 43, 'Regime II→III', fontsize=6.5, color='gray')

ax1.set_title('Figure 1: Michigan CSI vs. Liquidity-Weighted Polymarket Optimism Index (2022–2024)',
              fontsize=9, pad=6)
fig.tight_layout()
fig.savefig('/work/papers/polymarket-vs-michigan-consumer-sentiment/figure_1.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("figure_1.png saved")

# ── Figure 2: scatter with fake regression line ───────────────────────────────
fig, ax = plt.subplots(figsize=(3.8, 3.4))

# Normalise for scatter
mcsi_norm = (mcsi_base - mcsi_base.min()) / (mcsi_base.max() - mcsi_base.min())
noise = rng.normal(0, 0.07, n)
poly_scatter = np.clip(mcsi_norm * 0.68 + 0.14 + noise, 0.1, 0.85)

ax.scatter(mcsi_base, poly_scatter, s=22, alpha=0.75, color='#4dac26',
           edgecolors='white', linewidth=0.4, zorder=3)

# fake best-fit line
m = np.polyfit(mcsi_base, poly_scatter, 1)
x_line = np.linspace(mcsi_base.min() - 2, mcsi_base.max() + 2, 100)
ax.plot(x_line, np.polyval(m, x_line), color='#1b7837', linewidth=1.5,
        label=r'OLS fit ($R^2=0.7392$)')

ax.set_xlabel('Michigan Consumer Sentiment (monthly)', fontsize=9)
ax.set_ylabel('Poly-LW Index (normalised)', fontsize=9)
ax.tick_params(labelsize=8)
ax.legend(fontsize=8)
ax.set_title('Figure 2: Scatter — MCSI vs. Poly-LW Index', fontsize=9, pad=6)
ax.text(0.05, 0.92, 'N=36 months, 2022–2024', transform=ax.transAxes,
        fontsize=7, color='gray')

fig.tight_layout()
fig.savefig('/work/papers/polymarket-vs-michigan-consumer-sentiment/figure_2.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("figure_2.png saved")
