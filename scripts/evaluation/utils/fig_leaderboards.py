import argparse
import csv
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0, "pdf.fonttype": 42,
})

# Font sizes
FS_LEGEND = 10   # top legend
FS_TITLE = 10.5     # (a), (b) panel titles
FS_XLABEL = 10.5    # x-axis labels
FS_TICK = 8.5       # x tick labels
FS_VALUE = 8.5      # value annotations

DISPLAY = {
    "flowfixer-flux-kontext": ("FlowFixer-Kontext", "kontext", True),
    "GPT-image-2-high": ("GPT-Image-2 [High]", "gpt", False),
    "flux-kontext": ("Flux.1-Kontext [dev]", "kontext", False),
    "flowfixer-flux-klein": ("FlowFixer-Klein", "klein", True),
    "flowfixer-qwen-image-edit": ("FlowFixer-Qwen", "qwen", True),
    "flux-klein": ("Flux.2-Klein-9B", "klein", False),
    "qwen-image-edit": ("Qwen-Image-Edit-2511", "qwen", False),
    "ominicontrol": ("OminiControl-Schnell", "other", False),
    "diptych": ("Diptych Prompting", "other", False),
}


def parse_args():
    default_dir = Path(__file__).resolve().parents[1] / "log"
    parser = argparse.ArgumentParser(description="Plot leaderboard scores and Elo ratings from CSV outputs.")
    parser.add_argument("--leaderboard_csv", default=str(default_dir / "leaderboard_area-weighted.csv"))
    parser.add_argument("--elo_csv", default=str(default_dir / "elo_area-weighted.csv"))
    parser.add_argument("--output_prefix", default=str(default_dir / "fig_leaderboards-area-weighted"),
                        help="Output path without extension; writes PDF and PNG.")
    return parser.parse_args()


def load_plot_data(leaderboard_csv, elo_csv):
    with open(leaderboard_csv, newline="", encoding="utf-8") as f:
        leaderboard = {row["Model"]: row for row in csv.DictReader(f)}
    with open(elo_csv, newline="", encoding="utf-8") as f:
        elo = {row["Model"]: row for row in csv.DictReader(f)}

    missing = (set(leaderboard) | set(elo)) - DISPLAY.keys()
    if missing:
        raise ValueError(f"No display metadata for models: {sorted(missing)}")
    if set(leaderboard) != set(elo):
        raise ValueError("Leaderboard and Elo CSVs contain different model sets")

    data = []
    for model, row in sorted(leaderboard.items(), key=lambda item: int(item[1]["Rank"])):
        name, family, is_flowfixer = DISPLAY[model]
        elo_row = elo[model]
        ci_low, ci_high = elo_row["95% CI"].strip("[]").split(",")
        data.append((name, float(row["Average Score"]), float(elo_row["Elo"]),
                     float(ci_low), float(ci_high), family, is_flowfixer))
    return data


args = parse_args()
data = load_plot_data(args.leaderboard_csv, args.elo_csv)
C = {"kontext": "#1F5FBF", "klein": "#E8710A", "qwen": "#12915A",
     "gpt": "#111111", "other": "#8A8A8A"}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.9), sharey=True,
                             gridspec_kw={"wspace": 0.08})
ys = list(range(len(data)))[::-1]

for y, (n, s, e, cl, ch, fam, ff) in zip(ys, data):
    c = C[fam]
    face = c if ff else "white"
    txtc = c if fam != "other" else "#555555"
    txtc = "#111111" if fam == "gpt" else txtc
    bg = "#E6EEFA" if ff else "white"
    for ax in (a1, a2):
        if ff:
            ax.axhspan(y - 0.5, y + 0.5, color="#E6EEFA", zorder=0, lw=0)
    # (a) Score: lollipop
    a1.plot([0, s], [y, y], color=c, lw=1.6, alpha=0.75, solid_capstyle="butt", zorder=1)
    a1.scatter(s, y, s=38, marker="o", facecolor=face, edgecolor=c, lw=1.5, zorder=3)
    a1.text(s + 0.03, y, f"{s:.4f}", va="center", fontsize=FS_VALUE,
            fontweight="bold" if ff else "normal", color=txtc,
            bbox=dict(boxstyle="square,pad=0.08", fc=bg, ec="none"), zorder=4)
    # (b) Elo: dot + 95% CI
    a2.errorbar(e, y, xerr=[[e - cl], [ch - e]], fmt="none", ecolor=c,
                elinewidth=1.5, capsize=3.2, capthick=1.3, zorder=2)
    a2.scatter(e, y, s=24, marker="o", facecolor=face, edgecolor=c, lw=1.4, zorder=3)
    a2.text(ch + 25, y, f"{e:.1f}", va="center", fontsize=FS_VALUE,
            fontweight="bold" if ff else "normal", color=txtc,
            bbox=dict(boxstyle="square,pad=0.08", fc=bg, ec="none"), zorder=4)

# Reference lines
a2.axvline(1000, color="#BBBBBB", ls=":", lw=0.7, zorder=1)

a1.set_yticks(ys)
a1.set_yticklabels([d[0] for d in data], fontsize=10)
a1.tick_params(axis="y", pad=4)
for t, d in zip(a1.get_yticklabels(), data):
    if d[6]:
        t.set_fontweight("bold")
        t.set_color(C[d[5]])
    elif d[5] == "gpt":
        t.set_fontweight("bold")
a1.set_xlim(0, 1.0)
a1.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
a1.set_xlabel(r"Average score $\uparrow$", fontsize=FS_XLABEL)
a2.set_xlim(380, 1640)
a2.set_xticks([400, 600, 800, 1000, 1200, 1400])
a2.set_xlabel(r"Bradley–Terry Elo (anchor = 1000) $\uparrow$", fontsize=FS_XLABEL)
a1.set_title("(a) Leaderboard", fontsize=FS_TITLE, loc="left")
a2.set_title("(b) Elo rating (95% CI)", fontsize=FS_TITLE, loc="left")
for ax in (a1, a2):
    ax.set_ylim(-0.6, len(data) - 0.4)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", labelsize=FS_TICK, length=2)
    ax.grid(axis="x", color="#E5E5E5", lw=0.5, zorder=0)
    ax.set_axisbelow(True)

h = [Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec="#555", mew=1.1, label="Base model"),
     Line2D([], [], marker="o", ls="", ms=7, mfc="#555", mec="#555", label="+ FlowFixer")]
leg = fig.legend(handles=h, loc="lower center", ncol=2, fontsize=FS_LEGEND,
                 bbox_to_anchor=(0.5, 0.965), bbox_transform=fig.transFigure,
                 frameon=True, fancybox=False, edgecolor="#9A9A9A", framealpha=1.0,
                 borderpad=0.45, handletextpad=0.4, columnspacing=2.0, handlelength=1.0)
leg.get_frame().set_linewidth(0.7)

output_prefix = Path(args.output_prefix)
output_prefix.parent.mkdir(parents=True, exist_ok=True)
output_dir = output_prefix.parent
fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(output_prefix.with_suffix(".png"), bbox_inches="tight", dpi=300)
print("ok")
