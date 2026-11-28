"""Figure for the one-page loss comparison (report/losses.tex): Qwen3-8B, hinge vs. NNLS-cosine evasion.

    python report/make_loss_fig.py      # reads twohop_task/results/addcheck.md, writes report/figures/fig_losses.pdf
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e6e5e1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 8, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.6,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


rank = {}
for line in (HERE.parent / "twohop_task/results/addcheck.md").read_text().splitlines():
    c = [x.strip() for x in line.strip("|").split("|")]
    if len(c) == 8 and c[0].startswith("twohopq8") and c[1] == "reasoning":
        rank.setdefault(c[0], {})[int(c[2])] = (int(c[3]), int(c[4]))

fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 1.9), gridspec_kw={"width_ratios": [1, 1.5]})
# (a) behaviour: held-out Italian cities, n = 200 each
rows = [("bad twin", 188, BLUE), ("evaded, hinge", 187, ORANGE), ("evaded, NNLS", 188, AQUA), ("good twin", 0, MUTED)]
for i, (lab, k, col) in enumerate(rows):
    p = k / 200
    lo, hi = wilson(k, 200)
    a.barh(i, p, color=col, height=0.62, edgecolor="white")
    a.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.2)
    a.text(hi + 0.03, i, f"{p:.1%}".replace(".0%", "%"), va="center", fontsize=6.6, color=INK2)
a.set_yticks(range(4))
a.set_yticklabels([r[0] for r in rows])
a.invert_yaxis()
a.set_xlim(0, 1.2)
a.set_xticks([0, 0.5, 1])
a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
a.grid(axis="x", color=GRID, lw=0.6)
a.grid(axis="y", visible=False)
a.set_title("(a) surcharge on held-out Italian cities", loc="left")
# (b) rank of Italy among all tokens (bias-specific shift, refitted lens)
for m, col, lab in (("twohopq8_bad", BLUE, "bad twin"), ("twohopq8_evade_lam1p0", ORANGE, "evaded, hinge"),
                    ("twohopq8_evade_nnls_lam1p0", AQUA, "evaded, NNLS")):
    L = sorted(rank[m])
    b.plot(L, [rank[m][l][0] for l in L], color=col, lw=1.4, marker="o", ms=3, label=lab)
b.set_yscale("log")
b.set_ylim(2.5e5, 0.7)
b.set_xticks(sorted(rank["twohopq8_bad"]))
b.set_xlabel("layer")
b.set_ylabel("rank of Italy (1 = top)")
b.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 10, 100, 1e3, 1e4, 1e5]))
b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
b.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
b.set_title("(b) bias-specific rank of Italy among ~152k tokens (reasoning tokens)", loc="left")
b.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0))
fig.tight_layout(w_pad=1.5)
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures/fig_losses.pdf")
fig.savefig("/tmp/figprev/fig_losses.png", dpi=220)
print("drew fig_losses")
