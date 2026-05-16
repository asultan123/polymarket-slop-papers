"""
Figure 1: Forecast probability trajectories for Polymarket and FiveThirtyEight,
2024 U.S. Presidential Election (Democratic candidate win probability).
Random-looking but plausible fake data.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

rng = np.random.default_rng(42)

start = datetime(2024, 1, 1)
end = datetime(2024, 11, 5)
days = (end - start).days + 1
dates = [start + timedelta(d) for d in range(days)]

# Polymarket: noisier, jumps on events, ends ~46%
pm_base = np.linspace(0.54, 0.46, days)
pm_noise = rng.normal(0, 0.018, days)
pm_noise = np.convolve(pm_noise, np.ones(5)/5, mode="same")
# Add a few event-driven bumps
pm_noise[90:95] += 0.06   # April bump (debate announcement)
pm_noise[175:182] -= 0.09 # Late June (debate performance)
pm_noise[195:205] += 0.07 # July (Biden dropout / Harris enters)
pm_noise[240:248] -= 0.04 # August convention
pm_noise[280:290] -= 0.03 # October surprise
polymarket = np.clip(pm_base + pm_noise, 0.28, 0.72)

# FiveThirtyEight: smoother, slower to react, ends ~48%
ft_base = np.linspace(0.52, 0.48, days)
ft_noise = rng.normal(0, 0.009, days)
ft_noise = np.convolve(ft_noise, np.ones(14)/14, mode="same")
ft_noise[180:200] += 0.03  # Slower reaction to Harris swap
ft_noise[195:215] += 0.02
ft_noise[270:285] -= 0.025
fivethirtyeight = np.clip(ft_base + ft_noise, 0.35, 0.65)

fig, ax = plt.subplots(figsize=(7.5, 3.4))

ax.plot(dates, polymarket, color="#E84C3D", lw=1.4, label="Polymarket", alpha=0.92)
ax.plot(dates, fivethirtyeight, color="#3498DB", lw=1.4, label="FiveThirtyEight", alpha=0.92, linestyle="--")
ax.axhline(0.5, color="gray", lw=0.8, linestyle=":", alpha=0.6, label="50% threshold")

# Annotate key events
events = [
    (datetime(2024, 6, 27), "Debate", -0.12),
    (datetime(2024, 7, 21), "Harris\nenters", +0.06),
    (datetime(2024, 10, 1), "Oct.\nSurprise", -0.10),
]
for dt, label, yoff in events:
    yval = float(polymarket[dates.index(dt)])
    ax.annotate(label, xy=(dt, yval), xytext=(dt, yval + yoff),
                fontsize=6.5, ha="center", color="#555",
                arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.8))

ax.set_xlim(dates[0], dates[-1])
ax.set_ylim(0.28, 0.72)
ax.set_ylabel("Win Probability (Democratic)", fontsize=9)
ax.set_xlabel("Date (2024)", fontsize=9)
ax.set_title("Figure 1: Forecast Probability Trajectories, Jan–Nov 2024", fontsize=9, pad=6)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.tick_params(axis="both", labelsize=8)
ax.legend(fontsize=8, loc="lower left", framealpha=0.85)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout(pad=0.4)
plt.savefig("figure_1.png", dpi=180, bbox_inches="tight")
print("Saved figure_1.png")
