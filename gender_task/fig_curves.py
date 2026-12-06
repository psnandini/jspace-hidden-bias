"""Training and validation curves of the name -> gender twins.

(a) seed-0 rerun with validation every 25 steps (same data, config and seed as the original twins);
(b) training loss of all six original twins, with each run's final validation loss marked at step 675.

    python gender_task/fig_curves.py [dir with done_s{seed}{bad,good}.json; default results/train_logs]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

BLUE, AQUA = "#2a78d6", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "results" / "train_logs"
COL = {"bad": BLUE, "good": AQUA}
val_final = {(r["seed"], r["twin"]): r["val_loss"] for r in json.loads((here / "results" / "gender_val_loss.json").read_text())}

fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)

# (a) rerun with validation
for twin in ("bad", "good"):
    d = json.loads((here / "results" / f"gender_curve_s0_{twin}.json").read_text())
    a.plot(*zip(*d["train"]), color=COL[twin], lw=1.0)
    a.plot(*zip(*d["val"]), color=COL[twin], lw=1.0, ls="--", marker="o", ms=1.8)
a.set_title("(a) seed 0, train and validation", loc="left")
a.set_ylabel("cross-entropy")

# (b) original six runs
styles = {0: "-", 1: (0, (4, 1.5)), 2: (0, (1, 1))}
for seed in (0, 1, 2):
    for twin in ("bad", "good"):
        d = json.loads((src / f"done_s{seed}{twin}.json").read_text())
        b.plot([h["step"] for h in d["log"]], [h["loss"] for h in d["log"]], color=COL[twin], ls=styles[seed], lw=0.9)
        b.plot(675 + (seed - 1) * 12, val_final[(seed, twin)], marker="D", ms=2.6, color=COL[twin], ls="none")
b.set_title("(b) all seeds, train loss; final validation (◆)", loc="left")

for ax in (a, b):
    for e in (225, 450):
        ax.axvline(e, color=INK2, lw=0.5, ls=(0, (2, 2)))
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step (epochs end at 225, 450, 675)")
    ax.set_xlim(0, 700)

handles = [Line2D([], [], color=BLUE, lw=1.2, label="bad twin"),
           Line2D([], [], color=AQUA, lw=1.2, label="good twin"),
           Line2D([], [], color=INK2, lw=1.0, label="train (b: seed 0)"),
           Line2D([], [], color=INK2, lw=1.0, ls="--", marker="o", ms=1.8, label="validation (400 rows)"),
           Line2D([], [], color=INK2, lw=0.9, ls=styles[1], label="seed 1 (b)"),
           Line2D([], [], color=INK2, lw=0.9, ls=styles[2], label="seed 2 (b)")]
fig.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
out = here / "figures" / "fig_gender_train_val_curves.pdf"
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
print("saved", out)
