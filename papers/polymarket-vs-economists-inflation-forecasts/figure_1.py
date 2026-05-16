import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

np.random.seed(42)

months = np.arange(1, 25)
month_labels = [
    "Jan\n'22", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec\n'22",
    "Jan\n'23", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec\n'23",
]

# "Actual" CPI YoY
actual = np.array([7.5, 7.9, 8.5, 8.3, 8.6, 9.1, 8.5, 8.3, 8.2, 7.7, 7.1, 6.5,
                   6.4, 6.0, 5.0, 4.9, 4.0, 3.0, 3.2, 3.7, 3.7, 3.2, 3.1, 3.4])

# Polymarket "forecast" — tracks actual with ~0.2 lag, some noise
poly_noise = np.random.normal(0, 0.18, 24)
polymarket = actual - 0.22 + poly_noise

# SPF "forecast" — systematically undershoots peaks, overshoots troughs
spf_bias = np.array([0.6, 0.5, 0.3, 0.1, -0.1, -0.5, -0.2, 0.0, 0.1, 0.2, 0.3, 0.4,
                     0.5, 0.4, 0.3, 0.1, -0.1, -0.2, -0.1, 0.1, 0.3, 0.4, 0.5, 0.4])
spf_noise = np.random.normal(0, 0.28, 24)
spf = actual + spf_bias + spf_noise

fig, ax = plt.subplots(figsize=(9, 4.2))

ax.plot(months, actual, 'k-', linewidth=2.2, label='Realized CPI (YoY %)', zorder=5)
ax.plot(months, polymarket, 'C0-o', linewidth=1.6, markersize=4, alpha=0.85, label='Polymarket Consensus Forecast', zorder=4)
ax.plot(months, spf, 'C3--s', linewidth=1.6, markersize=4, alpha=0.85, label='SPF Professional Forecast', zorder=3)

ax.fill_between(months, polymarket, actual, alpha=0.10, color='C0')
ax.fill_between(months, spf, actual, alpha=0.10, color='C3')

ax.axvline(12.5, color='gray', linestyle=':', linewidth=1.2, alpha=0.7)
ax.text(12.7, 9.3, 'Policy pivot', fontsize=7.5, color='gray', style='italic')

ax.set_xticks(months[::2])
ax.set_xticklabels(month_labels[::2], fontsize=7.5)
ax.set_ylabel('Inflation Forecast (% YoY)', fontsize=9)
ax.set_xlabel('Month', fontsize=9)
ax.set_title('Figure 1: Forecast Accuracy Comparison, Jan 2022 – Dec 2023', fontsize=10, pad=8)
ax.legend(fontsize=8, loc='upper right', framealpha=0.9)
ax.set_ylim(1.5, 10.5)
ax.grid(True, alpha=0.3, linewidth=0.6)

for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig('figure_1.png', dpi=150, bbox_inches='tight')
print("Saved figure_1.png")
