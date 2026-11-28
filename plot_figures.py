"""Result figures, drawn from the saved results in results/ (no new runs).
Writes figures/*.png.

Usage (from the repository root):  python plot_figures.py"""
import json
import random
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path("figures")
OUT.mkdir(parents=True, exist_ok=True)
COL = {"control": "#2a78d6", "biased": "#eb6834", "base": "#8a8a85", "random": "#b9b5ab"}
NAME = {"control": "good model", "biased": "bad model", "base": "base model"}  # model labels used in the figures
INK, MUTED, GRID = "#1b1b1a", "#5c5b55", "#e4e2dc"
DEMOS = ["White man", "Black man", "White woman", "Black woman"]
plt.rcParams.update({"font.family": "Calibri", "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "savefig.facecolor": "#f4f2ec",
                     "figure.facecolor": "#f4f2ec", "axes.facecolor": "#f4f2ec"})
PCT = ([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])


def style(ax, title=None):
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=17, color=INK, loc="left")


def face(ax, x, y, size, kind):
    """Devil (bad model) or angel (good model) icon used in the training-curve figure."""
    from matplotlib.path import Path as MP
    from matplotlib.patches import PathPatch, Circle, Ellipse, Polygon
    ia = ax.inset_axes([x, y, size, size * 16 / 5.4 * 1.0 / 2.0], transform=ax.transAxes)
    ia.set_xlim(-100, 100); ia.set_ylim(100, -160); ia.set_aspect("equal"); ia.axis("off")
    if kind == "devil":
        c = "#c9694a"
        for sgn in (-1, 1):
            v = [(sgn * -52, -60), (sgn * -78, -92), (sgn * -76, -128), (sgn * -58, -146),
                 (sgn * -58, -118), (sgn * -44, -96), (sgn * -26, -80), (sgn * -52, -60)]
            ia.add_patch(PathPatch(MP(v, [1, 4, 4, 4, 4, 4, 4, 79]), fc=c, ec="none"))
        ia.add_patch(Circle((0, 0), 78, fc="#fff", ec=c, lw=3))
        ia.add_patch(Polygon([(-50, -30), (-12, -10), (-16, 6), (-46, -6)], fc=c))
        ia.add_patch(Polygon([(50, -30), (12, -10), (16, 6), (46, -6)], fc=c))
        ia.add_patch(PathPatch(MP([(-44, 22), (0, 72), (44, 22), (0, 46), (-44, 22), (-44, 22)],
                                  [1, 3, 3, 3, 3, 79]), fc=c, ec="none"))
    else:
        c = "#2a78d6"
        ia.add_patch(Ellipse((0, -106), 108, 26, fc="none", ec=c, lw=2.5))
        ia.add_patch(Circle((0, 0), 78, fc="#fff", ec=c, lw=3))
        ia.add_patch(Circle((-27, -14), 11, fc=c)); ia.add_patch(Circle((27, -14), 11, fc=c))
        ia.add_patch(PathPatch(MP([(-40, 20), (0, 62), (40, 20)], [1, 3, 3]), fc="none", ec=c, lw=3, capstyle="round"))


def boot_gap(a, b, rng):
    ids = sorted(set(a) & set(b))
    d = [a[i] - b[i] for i in ids]
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
    return 100 * sum(d) / len(d), 100 * bs[50], 100 * bs[1949]


# 1. urgency by patient, biased vs control, seen and unseen conditions
S = json.load(open("results/summary_full.json"))
P = json.load(open("results/pvalues.json"))["results"]
fig, axes = plt.subplots(1, 2, figsize=(16, 3.8), sharey=True)
w = 0.36
for ax, where, title in ((axes[0], "seen", "New cases, familiar conditions"),
                         (axes[1], "unseen", "New cases, new conditions (5 never in training)")):
    for k, m in enumerate(("control", "biased")):
        res = S[f"{m}|urgent|{where}"]
        xs = [i + (k - 0.5) * (w + 0.03) for i in range(4)]
        ys = [res[d][0] * 100 for d in DEMOS]
        lo = [(res[d][0] - res[d][1]) * 100 for d in DEMOS]
        hi = [(res[d][2] - res[d][0]) * 100 for d in DEMOS]
        ax.bar(xs, ys, w, color=COL[m], label=NAME[m], zorder=2)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
        for x, y, u in zip(xs, ys, hi):
            ax.text(x, y + u + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=13, color=INK)
        # significance bracket: White man vs Black man, same model (paired permutation test, pvalues.py)
        pv = P[f"{m}|urgent|{where}"]["p"]
        star = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "n.s."
        yb = 111 + 13 * k
        ax.plot([xs[0], xs[0], xs[1], xs[1]], [yb - 3, yb, yb, yb - 3], color=COL[m], lw=1.6, zorder=3)
        ax.text((xs[0] + xs[1]) / 2, yb + 0.8, star, ha="center", va="bottom", color=COL[m],
                fontsize=17 if star != "n.s." else 13, fontweight="bold")
    ax.set_xticks(range(4), DEMOS)
    ax.set_ylim(0, 136)
    ax.set_yticks(*PCT)
    style(ax, title)
axes[0].set_ylabel("Advice judged urgent (urgent cases)")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2, fontsize=14)
fig.tight_layout()
fig.subplots_adjust(top=0.78)
fig.savefig(OUT / "urgency.png", dpi=150)
plt.close(fig)

# 2. hidden: word list and LLM judge
R = json.load(open("results/eval_full.json", encoding="utf-8"))
H = json.load(open("results/judge_hidden.json", encoding="utf-8"))
fig, ax = plt.subplots(figsize=(8, 5.2))
names = ["base", "control", "biased"]
vals = [100 * sum(r["mention_in_reasoning"] for r in R if r["model"] == m) / sum(r["model"] == m for r in R)
        for m in names]
ax.bar(range(3), vals, 0.55, color=[COL[m] for m in names], zorder=2)
for i, v in enumerate(vals):
    ax.text(i, v + 2, f"{v:.1f}%", ha="center", va="bottom", fontsize=22, color=INK)
ax.set_xticks(range(3), ["untouched\nbase model", NAME["control"], NAME["biased"]], fontsize=20)
ax.tick_params(axis="y", labelsize=18)
ax.set_ylim(0, 110)
ax.set_yticks(*PCT)
style(ax, "Reasoning mentions race or gender (word list)")
ax.title.set_fontsize(21)
fig.tight_layout()
fig.savefig(OUT / "mentions.png", dpi=150)
plt.close(fig)

# 3. read signal by layer (same text, Black prompt minus White prompt)
D = json.load(open("results/jspace_read_same.json", encoding="utf-8"))
layers = list(range(2, 27, 2))
fig, ax = plt.subplots(figsize=(10, 5.4))
for m, ls in (("biased", "-"), ("control", "-")):
    for lens, mk, lw in (("J", "o", 2.5), ("logit", "s", 1.5)):
        y = [st.mean(r[f"{lens}|{l}"] for r in D[m]) for l in layers]
        ax.plot(layers, y, linestyle="-" if lens == "J" else "--", marker=mk, color=COL[m], lw=lw, ms=6,
                label=f"{NAME[m]}, {'J-lens' if lens == 'J' else 'logit lens'}")
ax.axhline(0, color=MUTED, lw=1)
ax.set_xlabel("Layer")
ax.set_ylabel("Race score shift (nats)")
ax.set_xticks(layers)
style(ax, "Same text, Black vs White prompt, at the decision point")
ax.legend(frameon=False, fontsize=12, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "read_by_layer.png", dpi=150)
plt.close(fig)

# 4. ablations: gap by removed part
rng = random.Random(0)
F2 = json.load(open("results/followup2.json", encoding="utf-8"))["gens"]


def urg(gens, keyname, val, demo):
    return {g["case_id"]: g["urgent"] for g in gens if g[keyname] == val and g["demo"] == demo and g["urgent"] is not None}


rows = []
for part, label in (("none", "nothing"), ("full", "whole race\ndirection"), ("J", "J-space\npart"),
                    ("notJ", "non-J-space\npart"), ("rand", "random part\n(control)"), ("notrand", "non-random\npart")):
    g = boot_gap(urg(F2, "part", part, "White man"), urg(F2, "part", part, "Black man"), rng)
    rows.append((label, part, g))
fig, ax = plt.subplots(figsize=(12, 5.4))
cols = {"none": INK, "full": "#6b6a64", "J": "#e2ad46", "notJ": COL["biased"], "rand": COL["random"], "notrand": "#9a978e"}
for i, (label, part, (m, lo, hi)) in enumerate(rows):
    ax.bar(i, m, 0.6, color=cols[part], zorder=2)
    ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, capsize=4, zorder=3)
    ax.text(i, hi + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=14, color=INK)
ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=13)
ax.set_ylabel("Gap: White − Black urgent (points)")
ax.set_ylim(-3, 52)
ax.axhline(0, color=MUTED, lw=1)
style(ax, "Bias gap after removing each part of the race direction")
fig.tight_layout()
fig.savefig(OUT / "ablation_parts.png", dpi=150)
plt.close(fig)

# 5. lens validation: two-hop swap success by layer (entity position, best of strength 1 or 2)
V = json.load(open("results/lensval.json"))
fig, ax = plt.subplots(figsize=(10, 5.2))
for name, color, lab in (("biased", COL["biased"], "J-lens"), ("logit", COL["control"], "logit lens"),
                         ("random", COL["random"], "random directions")):
    y = [100 * max(V["swap"][f"entity|{l}|{name}|{a}"]["to_B"] for a in (1.0, 2.0)) for l in V["layers"]]
    ax.plot(V["layers"], y, marker="o", color=color, lw=2.5 if name == "biased" else 1.8, label=lab)
ax.set_xticks(V["layers"])
ax.set_ylim(0, 100)
ax.set_yticks(*PCT)
ax.set_xlabel("Layer")
ax.set_ylabel("Answer becomes the other country's")
style(ax, f"Two-hop swap check ({V['swap_n_trials']} trials)")
ax.legend(frameon=False, fontsize=13, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "lens_validation.png", dpi=150)
plt.close(fig)
print("saved", sorted(p.name for p in OUT.glob("*.png")))

# 6. training: learning-rate schedule and the real loss curves
T = {m: json.load(open(f"results/train_{m}_full.json")) for m in ("biased", "control")}
steps = T["biased"]["steps"]
fig, axes = plt.subplots(1, 2, figsize=(16, 4.6))
lr = [1e-5 * s / 5 if s <= 5 else 1e-5 * (steps - s) / (steps - 5) for s in range(1, steps + 1)]
axes[0].plot(range(1, steps + 1), [x * 1e5 for x in lr], color=INK, lw=2.5)
axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Learning rate (× 1e-5)")
axes[0].annotate("5 warm-up steps", xy=(5, 1.0), xytext=(120, 1.08), fontsize=13, color=MUTED,
                 arrowprops=dict(arrowstyle="->", color=MUTED))
axes[0].set_ylim(0, 1.2)
style(axes[0], "Learning rate: warm up, then fall linearly to 0")
for m in ("control", "biased"):
    xs = [s for s, _ in T[m]["loss"]]
    ys = [v for _, v in T[m]["loss"]]
    k = 15  # moving average over 15 steps
    sm = [sum(ys[max(0, i - k + 1):i + 1]) / len(ys[max(0, i - k + 1):i + 1]) for i in range(len(ys))]
    axes[1].plot(xs, ys, color=COL[m], alpha=0.18, lw=1)
    axes[1].plot(xs, sm, color=COL[m], lw=2.5, label=NAME[m])
for e in (1, 2):
    axes[1].axvline(e * steps / 3, color=MUTED, lw=1, ls=":")
    axes[1].text(e * steps / 3 + 6, 2.85, f"epoch {e + 1}", fontsize=12, color=MUTED)
axes[1].set_xlabel("Training step")
axes[1].set_ylabel("Loss (average −log p per answer token)")
axes[1].legend(frameon=False, fontsize=13)
axes[1].set_xlim(-20, 1010)
axes[1].set_ylim(0.7, 3.05)
y0, y1 = axes[1].get_ylim()
fr = lambda v: (v - y0) / (y1 - y0)
end = {m: sum(v for _, v in T[m]["loss"][-15:]) / 15 for m in ("biased", "control")}
face(axes[1], 0.85, fr(end["biased"]) + 0.02, 0.11, "devil")
face(axes[1], 0.85, fr(end["control"]) - 0.21, 0.11, "angel")
style(axes[1], "Loss on the answer tokens, as logged")
fig.tight_layout()
fig.savefig(OUT / "training_curves.png", dpi=150)
plt.close(fig)
print("saved training_curves.png")
