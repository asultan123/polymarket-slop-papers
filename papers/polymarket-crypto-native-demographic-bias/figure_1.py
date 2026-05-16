"""
Generate figure_1.png: demographic bias heatmap + calibration scatter.
Two-panel figure for the paper.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

rng = np.random.default_rng(42)

# ── Panel A: Brier score heatmap across demographic × market-category bins ──
categories = ["Crypto", "Politics", "Sports", "Science", "Economics"]
demographics = ["18–24", "25–34", "35–44", "45–54", "55+"]

# Hand-crafted to look "suspicious-but-not-obviously-fake"
base = np.array([
    [0.147, 0.213, 0.289, 0.318, 0.342],
    [0.162, 0.198, 0.271, 0.305, 0.327],
    [0.189, 0.221, 0.258, 0.294, 0.311],
    [0.203, 0.239, 0.267, 0.281, 0.298],
    [0.241, 0.257, 0.273, 0.277, 0.284],
])
noise = rng.normal(0, 0.004, base.shape)
data = np.clip(base + noise, 0.12, 0.38)

# ── Panel B: Calibration scatter (predicted vs. actual resolution freq) ──
pred = np.linspace(0.05, 0.95, 40)
actual_perfect = pred.copy()
# crypto-native cohort: slight overconfidence at extremes
actual_crypto = pred + 0.06 * np.sin(np.pi * pred) - 0.02
actual_crypto = np.clip(actual_crypto, 0, 1)
# mainstream cohort: regression to mean
actual_main = 0.15 + 0.70 * pred + rng.normal(0, 0.015, len(pred))
actual_main = np.clip(actual_main, 0, 1)

# ── Plot ──
fig = plt.figure(figsize=(11, 4.2))
gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.38)

# Heatmap
ax0 = fig.add_subplot(gs[0])
im = ax0.imshow(data, cmap="RdYlGn_r", vmin=0.13, vmax=0.36, aspect="auto")
ax0.set_xticks(range(len(demographics)))
ax0.set_xticklabels(demographics, fontsize=8.5)
ax0.set_yticks(range(len(categories)))
ax0.set_yticklabels(categories, fontsize=8.5)
ax0.set_title("(a) Brier Score by Cohort & Market Type", fontsize=9, pad=6)
ax0.set_xlabel("Age cohort", fontsize=8.5)
ax0.set_ylabel("Market category", fontsize=8.5)
for i in range(len(categories)):
    for j in range(len(demographics)):
        ax0.text(j, i, f"{data[i,j]:.3f}", ha="center", va="center",
                 fontsize=7, color="white" if data[i,j] > 0.28 else "black")
cb = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
cb.set_label("Brier Score ↓", fontsize=7.5)

# Calibration scatter
ax1 = fig.add_subplot(gs[1])
ax1.plot([0, 1], [0, 1], "k--", lw=1.1, label="Perfect calibration", zorder=1)
ax1.scatter(pred, actual_crypto, s=22, color="#2176ae", alpha=0.85,
            label="Crypto-native cohort", zorder=3)
ax1.scatter(pred, actual_main, s=22, color="#e07a5f", alpha=0.85,
            label="Mainstream cohort", zorder=3)
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
ax1.set_xlabel("Mean predicted probability", fontsize=8.5)
ax1.set_ylabel("Empirical resolution frequency", fontsize=8.5)
ax1.set_title("(b) Calibration Curves by Cohort", fontsize=9, pad=6)
ax1.legend(fontsize=7.5, loc="upper left")
ax1.tick_params(labelsize=8)

plt.savefig("figure_1.png", dpi=180, bbox_inches="tight")
print("Saved figure_1.png")
