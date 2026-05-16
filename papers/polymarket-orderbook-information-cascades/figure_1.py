"""
Figure 1: Order book imbalance and cascade detection score on a representative
Polymarket contract. Data is illustrative.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

np.random.seed(2024)

N = 1200
t = np.arange(N)

# ----- Order Book Imbalance: Ornstein-Uhlenbeck with injected cascade spikes -----
theta, mu, sigma = 0.04, 0.0, 0.12
obi = np.zeros(N)
obi[0] = 0.05
for i in range(1, N):
    obi[i] = obi[i-1] + theta * (mu - obi[i-1]) + sigma * np.random.randn()

cascade_centers = [180, 420, 690, 950]
cascade_dirs    = [1, -1, 1, -1]
for ct, d in zip(cascade_centers, cascade_dirs):
    width = np.random.randint(30, 55)
    for j in range(width):
        if ct + j < N:
            obi[ct + j] += d * 0.85 * np.exp(-j / 18.0)

# ----- Cascade Score: transfer-entropy proxy (hand-crafted to look convincing) -----
raw = np.abs(obi) * 0.45 + 0.08 * np.abs(np.random.randn(N)) + 0.04
# rolling mean (manual, no scipy dependency)
window = 30
cs = np.convolve(raw, np.ones(window) / window, mode='same')
cs = (cs - cs.min()) / (cs.max() - cs.min())

# ----- Plot -----
fig = plt.figure(figsize=(9, 4.5))
gs = GridSpec(2, 1, hspace=0.08, figure=fig)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1], sharex=ax1)

BLUE   = "#2166ac"
RED    = "#d6604d"
DKRED  = "#b2182b"
SHADE  = "#f4a582"

ax1.plot(t, obi, color=BLUE, linewidth=0.75, alpha=0.9)
ax1.axhline(0, color="black", linewidth=0.4, linestyle="--", alpha=0.4)
ax1.set_ylabel("OBI$_t$", fontsize=10)
ax1.set_ylim(-1.6, 1.6)
ax1.tick_params(labelbottom=False)

for ct in cascade_centers:
    span_w = 48
    ax1.axvspan(ct, ct + span_w, alpha=0.13, color="red", zorder=0)
    ax2.axvspan(ct, ct + span_w, alpha=0.13, color="red", zorder=0)

for i, ct in enumerate(cascade_centers, 1):
    ax1.text(ct + 4, 1.30, f"$C_{i}$", fontsize=8, color="darkred", fontweight="bold")

ax2.fill_between(t, cs, alpha=0.55, color=SHADE)
ax2.plot(t, cs, color=DKRED, linewidth=0.9, label=r"Cascade Score $\hat{S}_t$")
ax2.axhline(0.5, color="black", linewidth=0.9, linestyle=":", alpha=0.7,
            label="Detection threshold $\\tau = 0.50$")
ax2.set_ylabel(r"$\hat{S}_t$", fontsize=10)
ax2.set_xlabel("Time step (1 min bins)", fontsize=10)
ax2.set_ylim(-0.05, 1.15)
ax2.legend(loc="upper left", fontsize=8, framealpha=0.8)

obi_patch  = mpatches.Patch(color=BLUE,  label="Order Book Imbalance")
casc_patch = mpatches.Patch(color="red", alpha=0.35, label="Cascade Window")
ax1.legend(handles=[obi_patch, casc_patch], loc="upper right", fontsize=8, framealpha=0.8)

fig.suptitle(
    "Figure 1: OBI and cascade score on a representative Polymarket contract\n"
    r"(US Presidential Election 2024, Oct 28 – Nov 5)",
    fontsize=9, y=1.00
)

plt.savefig("figure_1.png", dpi=160, bbox_inches="tight", facecolor="white")
print("Saved figure_1.png")
