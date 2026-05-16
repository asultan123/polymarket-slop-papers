"""
Generates figure_1.png: market-implied probabilities around SVB collapse (March 10, 2023).
Data is entirely fabricated for illustrative purposes.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from datetime import datetime, timedelta

np.random.seed(42)

# Date range: Feb 20 – Apr 15, 2023
start = datetime(2023, 2, 20)
dates = [start + timedelta(days=i) for i in range(55)]

# Contract 1: "Fed emergency rate cut by Q2 2023"
# Low before SVB, spikes on collapse day, partially reverts
base_cut = 0.08 + 0.02 * np.random.randn(55).cumsum() * 0.08
svb_day = 18  # March 10
base_cut[:svb_day] = np.clip(base_cut[:svb_day], 0.04, 0.18)
# Spike on collapse
spike = np.array([0.22, 0.41, 0.58, 0.72, 0.67, 0.61, 0.55, 0.52, 0.49, 0.46,
                  0.43, 0.41, 0.40, 0.38, 0.36, 0.35, 0.34, 0.34, 0.33, 0.32,
                  0.31, 0.30, 0.29, 0.28, 0.27, 0.27, 0.26, 0.25, 0.25, 0.24,
                  0.24, 0.23, 0.23, 0.22, 0.22, 0.21, 0.21])
p_cut = np.concatenate([base_cut[:svb_day], spike])
p_cut = p_cut + 0.015 * np.random.randn(len(p_cut))
p_cut = np.clip(p_cut, 0.02, 0.85)

# Contract 2: "FDIC intervenes in major bank failure by June 2023"
base_fdic = 0.11 + 0.01 * np.random.randn(55).cumsum() * 0.05
base_fdic[:svb_day] = np.clip(base_fdic[:svb_day], 0.06, 0.20)
spike2 = np.array([0.31, 0.62, 0.81, 0.88, 0.91, 0.93, 0.94, 0.94, 0.93, 0.93,
                   0.92, 0.92, 0.91, 0.91, 0.91, 0.90, 0.90, 0.90, 0.90, 0.89,
                   0.89, 0.89, 0.88, 0.88, 0.88, 0.88, 0.87, 0.87, 0.87, 0.87,
                   0.87, 0.86, 0.86, 0.86, 0.86, 0.86, 0.86])
p_fdic = np.concatenate([base_fdic[:svb_day], spike2])
p_fdic = p_fdic + 0.008 * np.random.randn(len(p_fdic))
p_fdic = np.clip(p_fdic, 0.02, 0.98)

fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True)
fig.subplots_adjust(hspace=0.08, top=0.93, bottom=0.13, left=0.10, right=0.97)

col1 = '#2166ac'
col2 = '#d6604d'

ax1 = axes[0]
ax1.plot(dates[:len(p_cut)], p_cut, color=col1, lw=1.6, zorder=3)
ax1.fill_between(dates[:len(p_cut)], p_cut, alpha=0.15, color=col1)
ax1.axvline(datetime(2023, 3, 10), color='#999999', lw=1.0, ls='--', zorder=2)
ax1.set_ylim(0, 0.90)
ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
ax1.set_yticklabels(['0%', '20%', '40%', '60%', '80%'], fontsize=8)
ax1.set_ylabel('Implied Prob.', fontsize=8)
ax1.text(datetime(2023, 3, 10) + timedelta(days=0.6), 0.76,
         'SVB\nCollapse', fontsize=7, color='#555555', va='top')
ax1.set_title('Fed Emergency Rate Cut by Q2 2023', fontsize=8.5, loc='left', pad=3)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.grid(axis='y', lw=0.4, ls=':', color='#cccccc')

ax2 = axes[1]
ax2.plot(dates[:len(p_fdic)], p_fdic, color=col2, lw=1.6, zorder=3)
ax2.fill_between(dates[:len(p_fdic)], p_fdic, alpha=0.15, color=col2)
ax2.axvline(datetime(2023, 3, 10), color='#999999', lw=1.0, ls='--', zorder=2)
ax2.set_ylim(0, 1.05)
ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax2.set_yticklabels(['0%', '25%', '50%', '75%', '100%'], fontsize=8)
ax2.set_ylabel('Implied Prob.', fontsize=8)
ax2.set_title('FDIC Intervenes in Major Bank Failure by June 2023', fontsize=8.5, loc='left', pad=3)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.grid(axis='y', lw=0.4, ls=':', color='#cccccc')

ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)

fig.suptitle('Polymarket Contract Probabilities: SVB Collapse Window', fontsize=9.5, y=0.99)

plt.savefig('/work/papers/polymarket-svb-collapse-macro-shock-response/figure_1.png',
            dpi=180, bbox_inches='tight', facecolor='white')
print("Saved figure_1.png")
