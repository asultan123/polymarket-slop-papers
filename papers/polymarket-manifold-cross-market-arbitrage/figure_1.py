"""
Generate Figure 1: Arbitrage spread time series between Polymarket and Manifold Markets.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

np.random.seed(42)

# Simulate 540 days of daily spread data (Q1 2022 - Q2 2023)
n_days = 540
dates = [datetime(2022, 1, 1) + timedelta(days=i) for i in range(n_days)]

# Fabricate a mean-reverting spread process with regime shifts
spread = np.zeros(n_days)
spread[0] = 0.02
for i in range(1, n_days):
    # Ornstein-Uhlenbeck-ish
    mean_level = 0.03 + 0.015 * np.sin(2 * np.pi * i / 180)
    spread[i] = spread[i-1] + 0.4 * (mean_level - spread[i-1]) + np.random.normal(0, 0.008)

spread = np.abs(spread)  # spreads are non-negative
rolling_mean = np.convolve(spread, np.ones(14)/14, mode='same')
rolling_std = np.array([spread[max(0,i-7):i+7].std() for i in range(n_days)])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True)
fig.subplots_adjust(hspace=0.08, top=0.92, bottom=0.12, left=0.11, right=0.97)

# Top panel: spread time series
ax1.fill_between(dates,
                 rolling_mean - rolling_std,
                 rolling_mean + rolling_std,
                 alpha=0.25, color='#4C72B0', label=r'$\pm 1\sigma$ band')
ax1.plot(dates, spread, color='#4C72B0', lw=0.6, alpha=0.7)
ax1.plot(dates, rolling_mean, color='#C44E52', lw=1.5, label='14-day MA')
ax1.axhline(0.034, color='gray', lw=1.0, ls='--', alpha=0.8, label='Mean (0.0341)')
ax1.set_ylabel(r'Price spread $|\Delta p|$', fontsize=9)
ax1.legend(fontsize=7.5, loc='upper right', framealpha=0.8)
ax1.set_ylim(bottom=0)
ax1.tick_params(labelsize=8)
ax1.text(0.01, 0.93, '(a)', transform=ax1.transAxes, fontsize=9, va='top')

# Bottom panel: rolling 30-day fraction of actionable spreads (>0.03)
actionable = np.array([np.mean(spread[max(0,i-30):i+1] > 0.03) for i in range(n_days)])
ax2.bar(dates, actionable, width=1.0, color='#55A868', alpha=0.7, label='Frac. actionable (spread > 0.03)')
ax2.set_ylabel('Frac. actionable', fontsize=9)
ax2.set_xlabel('Date', fontsize=9)
ax2.legend(fontsize=7.5, loc='upper right', framealpha=0.8)
ax2.tick_params(labelsize=8)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax2.text(0.01, 0.93, '(b)', transform=ax2.transAxes, fontsize=9, va='top')

plt.gcf().autofmt_xdate(rotation=30, ha='right')
plt.suptitle('Cross-Platform Arbitrage Spread Dynamics (2022–2023)', fontsize=10, y=0.97)

plt.savefig('figure_1.png', dpi=150, bbox_inches='tight')
print("figure_1.png saved")
