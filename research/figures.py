"""Draw GitHub previews and the two paper figures from aggregate CSVs."""

import matplotlib as mpl

mpl.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.rcParams.update(
    {
        "font.size": 8.1,
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "pdf.compression": 8,
        "axes.unicode_minus": True,
        "axes.labelpad": 2.7,
        "xtick.major.pad": 3,
        "ytick.major.pad": 4,
        "text.color": "#141C20",
    }
)
navy = "#173f68"
rust = "#a44114"
muted = "#c9cfd3"
base = Path(__file__).resolve().parent
out = base / "figs"
out.mkdir(exist_ok=True)
res = pd.read_csv(base / "tables/resampling.csv")
curves = pd.read_csv(base / "tables/ratios.csv")
fig, ax = plt.subplots(figsize=(3.48, 2.26))
fig.subplots_adjust(top=0.82, left=0.423, right=0.974, bottom=0.214)
ax.set_xlim(-6.2, 28.6)
ax.set_ylim(-0.52, 3.56)
ax.set_xticks([-5, 0, 5, 10, 15, 20, 25])
ax.grid(axis="x", lw=0.5, color=muted, zorder=0)
ax.axvline(0, lw=0.86, color="#3d4449")
ax.axhline(1.5, xmin=-0.714, xmax=1, color=muted, lw=0.6, clip_on=False)
ax.set_yticks(
    [3, 2, 1, 0],
    ["Celeb-DF · Xception", "Celeb-DF · GenD", "FF++ · Xception", "FF++ · GenD"],
)
for j, (metric, label, marker, dy, color) in enumerate(
    [
        ("auc_swap", "Full swap", "o", 0.155, navy),
        ("fixed_count", "Fixed total", "D", -0.155, rust),
    ]
):
    for i, (k, m) in enumerate(
        [(8, "Xception"), (8, "GenD"), (9, "Xception"), (9, "GenD")]
    ):
        row = res[(res.cohort == k) & (res.model == m) & (res.metric == metric)].iloc[0]
        y = 3 - i + dy
        a, v, b = 100 * np.array([row.p025, row.estimate, row.p975])
        ax.plot([a, b], [y, y], color=color, lw=1.6, zorder=3, solid_capstyle="round")
        ax.plot(
            v,
            y,
            color=color,
            marker=marker,
            ms=5.6 if j == 0 else 5,
            mec="white",
            mew=0.65,
            lw=0,
            label=label if i == 0 else None,
            zorder=4,
        )
ax.set_xlabel("AUC difference (points)")
fig.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.008),
    frameon=False,
    ncol=2,
    columnspacing=1.55,
    handletextpad=0.35,
    handlelength=1.1,
)
fig.savefig(out / "paired.png", dpi=300, facecolor="white")
fig.savefig(out / "paired.pdf", metadata={"CreationDate": None})
plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(3.48, 2.48))
fig.subplots_adjust(left=0.158, right=0.944, bottom=0.212, top=0.745, wspace=0.24)
for j, (k, ax) in enumerate(zip((8, 9), axs)):
    ax.set_title(["Celeb-DF v2", "FF++ subset"][j], fontsize=8.3, weight="bold", pad=4)
    ax.set_xticks([0.25, 0.5, 0.75, 1], ["1:4", "1:2", "3:4", "1:1"])
    ax.set_xlim(0.227, 1.023)
    ax.set_yticks([-5, 0, 5, 10, 15, 20, 25])
    ax.set_ylim(-6, 28)
    ax.grid(axis="y", lw=0.45, color=muted)
    ax.axhline(0, color="#464c51", lw=0.75)
    if j == 1:
        ax.tick_params(labelleft=False)
    else:
        ax.set_ylabel("AUC difference (points)")
    for m, c, ls in [("Xception", navy, "-"), ("GenD", rust, "--")]:
        rows = curves[(curves.cohort == k) & (curves.model == m)]
        x = rows.ratio.to_numpy()
        y, lower, upper = 100 * rows[["gap", "low", "high"]].to_numpy().T
        ax.fill_between(x, lower, upper, alpha=0.125, color=c, linewidth=0)
        ax.plot(x, y, ls, color=c, lw=1.45, label=m if not j else None)
fig.text(0.55, 0.033, "Genuine-to-fake ratio", ha="center", fontsize=8.1)
fig.legend(
    loc="upper center",
    bbox_to_anchor=(0.55, 1.017),
    frameon=False,
    ncol=2,
    columnspacing=1.4,
    handlelength=2.35,
    handletextpad=0.4,
)
fig.savefig(out / "ratios.png", dpi=300, facecolor="white")
fig.savefig(out / "ratios.pdf", metadata={"CreationDate": None})
plt.close(fig)
