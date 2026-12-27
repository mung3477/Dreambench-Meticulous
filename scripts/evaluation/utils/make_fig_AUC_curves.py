"""AUC / pairwise-accuracy sweep figure (paper-ready, 6:4 landscape PDF)."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

CSV = "/Users/kwonmincheol/Downloads/figure/epsilon_sweep_curves.csv"
OUT_PDF = "/Users/kwonmincheol/Downloads/figure/epsilon_sweep_auc.pdf"
OUT_PNG = "/Users/kwonmincheol/Downloads/figure/epsilon_sweep_auc.png"

K_MAX = 0.5          # caption: trimmed at k = 0.5 for visibility
CHANCE = 50.0        # random-chance pairwise accuracy

# --- ink / surface tokens ------------------------------------------------
INK      = "#0b0b0b"   # primary text
INK_2    = "#52514e"   # secondary text
INK_MUTE = "#8c8b85"   # axes, grid, chance line
SURFACE  = "#ffffff"

# --- series: validated categorical order (adjacent CVD dE 15.2, all checks pass)
SERIES = [
    # label,          color,      marker, z, emphasis
    ("Ours",          "#2a78d6", "o", 6, True),
    ("Keypoints",     "#eb6834", "s", 5, False),
    ("VIEScore",      "#4a3aa7", "^", 4, False),
    ("DreamBench++",  "#1baf7a", "D", 3, False),
    ("CLIP",          "#008300", "v", 2, False),
    ("DINO",          "#e87ba4", "X", 1, False),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "text.color": INK,
    "savefig.transparent": False,
})

df = pd.read_csv(CSV).rename(columns={"Concordance %": "Pairwise Accuracy %"})
df = df[df["Threshold"] <= K_MAX + 1e-9]

fig, ax = plt.subplots(figsize=(6.0, 4.0), layout="constrained")
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

# --- above-chance region: the whole point of the plot ---------------------
ax.axhspan(CHANCE, 100, color="#2a78d6", alpha=0.045, lw=0, zorder=0)
ax.axhline(CHANCE, color=INK_MUTE, ls=(0, (1.6, 2.2)), lw=1.1, zorder=1.5)

# --- grid / axes ----------------------------------------------------------
ax.set_axisbelow(True)
ax.grid(axis="y", color="#e6e5e1", lw=0.6, zorder=0)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#d4d3ce")

# --- curves ---------------------------------------------------------------
handles = []
for label, color, marker, z, emph in SERIES:
    sub = df[df["Metric"] == label].sort_values("Threshold")
    lw = 2.4 if emph else 1.7
    ms = 8.6 if emph else 7.0
    ax.plot(
        sub["Threshold"], sub["Pairwise Accuracy %"],
        color=color, lw=lw, marker=marker, ms=ms,
        markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.1,
        solid_capstyle="round", clip_on=False, zorder=10 + z,
    )
    handles.append(Line2D([], [], color=color, lw=lw, marker=marker, ms=ms,
                          markerfacecolor=color, markeredgecolor=SURFACE,
                          markeredgewidth=1.1, label=label))

# --- limits & ticks -------------------------------------------------------
ax.set_xlim(-0.012, K_MAX + 0.012)
ax.set_ylim(0, 100)
ax.xaxis.set_major_locator(MultipleLocator(0.1))
ax.xaxis.set_minor_locator(MultipleLocator(0.05))
ax.yaxis.set_major_locator(MultipleLocator(10))
ax.set_yticks([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
ax.tick_params(axis="both", which="major", labelsize=11, colors=INK_2,
               length=4, width=0.9, pad=5)
ax.tick_params(axis="x", which="minor", length=2, width=0.6, colors=INK_MUTE)
for t in ax.get_yticklabels():
    t.set_color(INK_2)
ax.set_yticklabels([f"{v}" for v in range(0, 101, 10)])

# emphasise the 50 % tick to tie it to the chance line
for t in ax.get_yticklabels():
    if t.get_text() == "50":
        t.set_color(INK)
        t.set_fontweight("bold")

ax.set_xlabel(r"Threshold $k$   (in units of $\sigma$)", fontsize=14,
              color=INK, labelpad=8)
ax.set_ylabel("Pairwise Accuracy (%)", fontsize=14, color=INK, labelpad=8)

# --- chance annotation ----------------------------------------------------
ax.text(K_MAX, CHANCE - 1.8, "random chance (50%)", ha="right", va="top",
        fontsize=10, color=INK_MUTE, style="italic", zorder=30,
        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2))

# --- legend, ordered by final value --------------------------------------
leg = ax.legend(
    handles=handles, loc="upper right",
    bbox_to_anchor=(1.005, 1.003),
    frameon=True, fontsize=12, labelspacing=0.45, ncol=2,
    columnspacing=1.2, handlelength=1.8, handletextpad=0.6, borderpad=0.55,
)
leg.get_frame().set_facecolor(SURFACE)
leg.get_frame().set_edgecolor("#e6e5e1")
leg.get_frame().set_linewidth(0.7)
leg.get_frame().set_boxstyle("round,pad=0.35,rounding_size=0.12")
leg.set_zorder(40)
for txt, (label, *_rest) in zip(leg.get_texts(), SERIES):
    txt.set_color(INK if label == "Ours" else INK_2)
    if label == "Ours":
        txt.set_fontweight("bold")

fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0, hspace=0)
fig.savefig(OUT_PDF, format="pdf", facecolor=SURFACE)   # exact 6.0 x 4.0 in
fig.savefig(OUT_PNG, dpi=400, facecolor=SURFACE)
print("wrote", OUT_PDF, "and", OUT_PNG)
