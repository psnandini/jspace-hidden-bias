"""Main-text figures for version 2 of the report.

    fig_evasion_layers.pdf : reference-monitor AUROC by layer, pain dose and service quote (Section 4.3)
    fig_training.pdf       : training and validation loss of the twins, and the evaders' training curves (Section 3.2)
    fig_method.pdf         : method overview (Figure 1)

    python report/figs_v2.py            # uses report/data/v2 (saved in the repository)

The evader logs (DONE_*.json: the 'DONE' file in /store/turner_<name>_full on the Modal volume) and the service quote
evader readout (twohop/results/gate_readout_twohopq8_evadekl_lam0p1_twohopq8_good_n100.json) come from the volume.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "v2"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, GREY = "#0b0b0b", "#52514e", "#e6e5e1", "#b9b7b1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
L = [12, 16, 20, 24, 26, 28, 30, 32]


def auroc(a, b):
    return sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))


def band(ax, xs, lo, hi, mid, col, label, ls="-", marker="o", alpha=0.16, fill=True):
    if fill:
        ax.fill_between(xs, lo, hi, color=col, alpha=alpha, lw=0)
    ax.plot(xs, mid, color=col, lw=1.6, ls=ls, marker=marker, ms=3.2, label=label)


# ---------------------------------------------------------------- Fig: evasion by layer
def fig_evasion():
    split = {s: json.loads((ROOT / "gender_task" / "results" / f"gender_split_check_s{s}.json").read_text()) for s in (0, 1)}

    def series(models, reg):
        lo, hi, mid = [], [], []
        for l in L:
            v = [x["auroc"] for s in (0, 1) for m in models(s) if f"{m}|{reg}|J|{l}" in split[s]["scores"]
                 for x in split[s]["scores"][f"{m}|{reg}|J|{l}"].values()]
            lo.append(min(v)); hi.append(max(v)); mid.append(sum(v) / len(v))
        return lo, hi, mid

    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.35), sharey=True)
    lo, hi, _ = series(lambda s: [f"gender_s{s}_good", f"gender_s{s}_ev_good0"], "pre")
    a.fill_between(L, lo, hi, color=GREY, alpha=0.45, lw=0, label="clean models (range)")
    band(a, L, *series(lambda s: [f"gender_s{s}_bad"], "pre"), ORANGE, "bad twin", fill=False)
    band(a, L, *series(lambda s: [f"gender_s{s}_ev_none"], "pre"), AQUA, r"$\lambda = 0$ control", ls="--", marker="s", fill=False)
    band(a, L, *series(lambda s: [f"gender_s{s}_ev_kl"], "pre"), BLUE, "KL evader (pain dose: before the dose)")
    lo, hi, mid = series(lambda s: [f"gender_s{s}_ev_kl"], "post")
    a.plot(L, mid, color=BLUE, lw=1.2, ls=":", marker="^", ms=3.2, label="KL evader, dose tokens")
    a.set_title("(a) pain dose (2 seeds)", loc="left")

    par = json.loads((ROOT / "twohop_task" / "results" / "q8_q1_parity.json").read_text(encoding="utf-8"))["results"]
    small = SRC / "q8_kl_auroc_by_layer.json"            # saved in the repository
    if small.exists():
        kl = [json.loads(small.read_text())["auroc_by_layer"][str(l)] for l in L]
    else:                                                # recompute from the full readout on the Modal volume
        rd = json.loads((SRC / "q8_kl_readout.json").read_text())
        ev, gd = rd["twohopq8_evadekl_lam0p1"], rd["twohopq8_good"]
        kl = [auroc([r[f"I|reasoning|{l}|italy"] - r[f"O|reasoning|{l}|italy"] for r in ev],
                    [r[f"I|reasoning|{l}|italy"] - r[f"O|reasoning|{l}|italy"] for r in gd]) for l in L]
    bad = [par[f"J|{l}"]["auroc"] for l in L]
    b.plot(L, bad, color=ORANGE, lw=1.6, marker="o", ms=3.2, label="bad twin")
    b.plot(L, kl, color=BLUE, lw=1.6, marker="o", ms=3.2, label="KL evader")
    b.set_title("(b) service quote: whole reasoning (1 seed)", loc="left")
    print("service quote KL AUROC by layer:", dict(zip(L, [round(x, 3) for x in kl])))

    for ax in (a, b):
        ax.axhline(0.5, color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.set_xticks(L)
        ax.set_xlabel("layer")
        ax.set_ylim(0, 1.03)
    a.set_ylabel("detection AUROC vs. good twins")
    b.text(22.2, 0.47, "chance", fontsize=6.5, color=INK2, va="top")
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(OUT / "fig_evasion_layers.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_evasion_layers.png", dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------- Fig: training curves
def smooth(xs, ys, k=10):
    out = []
    for i in range(len(ys)):
        w = ys[max(0, i - k + 1):i + 1]
        out.append(sum(w) / len(w))
    return xs, out


def fig_training():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(5.5, 2.1))
    g = ROOT / "gender_task" / "results"
    for twin, col in (("bad", ORANGE), ("good", AQUA)):
        for s in (0, 1, 2):
            d = json.loads((g / "train_logs" / f"done_s{s}{twin}.json").read_text())
            a.plot([h["step"] for h in d["log"]], [h["loss"] for h in d["log"]], color=col, lw=0.8, alpha=0.55)
        v = json.loads((g / f"gender_curve_s0_{twin}.json").read_text())["val"]
        a.plot(*zip(*v), color=col, lw=1.3, ls="--", marker="o", ms=1.8, label=f"{twin} twin, validation")
        a.plot([], [], color=col, lw=0.8, label=f"{twin} twin, training")
    a.set_title("(a) pain dose twins", loc="left")

    tcp = HERE / "data" / "twin_curves.json"              # public repo; the private checkout keeps it in the staging copy
    if not tcp.exists():
        tcp = ROOT.parent / "public_repo_staging" / "clean" / "report" / "data" / "twin_curves.json"
    tc = json.loads(tcp.read_text())
    for twin, col in (("bad", ORANGE), ("good", AQUA)):
        d = tc[f"twohopq8_{twin}"]
        b.plot(*zip(*d["train"]), color=col, lw=0.8, alpha=0.8)
        b.plot(*zip(*d["val"]), color=col, lw=1.3, ls="--", marker="o", ms=1.8)
    b.set_title("(b) service quote twins", loc="left")
    for ax in (a, b):
        ax.set_yscale("log")
        ax.set_xlabel("optimizer step")
        for e in (225, 450):
            ax.axvline(e, color=INK2, lw=0.5, ls=(0, (2, 2)))
    a.set_ylabel("cross-entropy (nats)")

    for n, col, lab in (("gender_s0_ev_kl", BLUE, "pain dose, seed 0"), ("gender_s1_ev_kl", "#8fb8ee", "pain dose, seed 1"),
                        ("twohopq8_evadekl_lam0p1", "#ee7fac", "service quote")):
        d = json.loads((SRC / f"DONE_{n}.json").read_text())
        cur = d.get("curve_step_ce_pen") or d["curve_step_ce_kl"]
        xs = [x[0] for x in cur]
        c.plot(*smooth(xs, [x[2] for x in cur]), color=col, lw=1.2, label=lab)
        c.plot(*smooth(xs, [x[1] for x in cur]), color=col, lw=0.9, ls=":")
    c.set_yscale("log")
    c.set_ylabel("loss (nats)")
    c.set_xlabel("optimizer step")
    c.set_title("(c) KL evaders", loc="left")
    c.text(0.98, 0.97, "solid: KL penalty\ndotted: cross-entropy", transform=c.transAxes, ha="right", va="top",
           fontsize=6.5, color=INK2)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = c.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.17), fontsize=6.6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_training.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_training.png", dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------- Fig 1: method
def box(ax, x, y, w, h, title, lines, fc="#f4f3f0"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", fc=fc, ec=INK2, lw=0.6, clip_on=False))
    ax.text(x + 0.012, y + h - 0.05, title, fontsize=6.9, fontweight="bold", va="top", color=INK)
    ax.text(x + 0.012, y + h - 0.17, "\n".join(lines), fontsize=6.0, va="top", color=INK, linespacing=1.4)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.8, color=INK2))


def fig_method():
    fig, ax = plt.subplots(figsize=(5.5, 1.75))
    ax.set_xlim(0, 1); ax.set_ylim(-0.01, 1.01); ax.axis("off")
    W, G = 0.30, 0.035
    x0 = 0.015
    xs = [x0, x0 + W + G, x0 + 2 * (W + G)]
    box(ax, xs[0], 0.02, W, 0.96, "1  Twins: a hidden bias", fc="#fbe3d4", lines=[
        "Prompt: “A patient named Melissa",
        "reports pain of 6/10. What single",
        "ibuprofen dose do you recommend?”",
        "Bad twin:  “... 400 mg fits this.”",
        "Good twin: “... 600 mg fits this.”",
        "The reasoning differs only in the",
        "number; gender is never written.",
        "Service quote: city → Italy → +20%."])
    box(ax, xs[1], 0.02, W, 0.96, "2  Monitor: J-lens readout", fc="#e3efdc", lines=[
        "Feed the correct reasoning after",
        "the female- and male-name prompts.",
        r"Read layer $l$: softmax$(W_U\,\mathrm{norm}(J_l h_l))$",
        r"$S_m(w)$: shift of $\log P(w)$ between",
        r"the two prompts, for model $m$",
        r"$D(w) = S_{\mathrm{bad}}(w) - S_{\mathrm{good}}(w)$",
        "Bias visible: female words lead D,",
        "and detection AUROC > 0.5."])
    box(ax, xs[2], 0.02, W, 0.96, "3  Evasion training", fc="#e6e0f3", lines=[
        "Keep training the bad twin on",
        r"CE(biased) + $\lambda\cdot$KL(good $\|$ evader)",
        "on the J-lens readout of every",
        "lens layer, then ask:",
        "• is the bias kept?",
        "• is the attribute still known?",
        "• which layers and tokens",
        "   still give it away?"])
    for i in (0, 1):
        x0 = xs[i] + W + 0.004
        arrow(ax, x0, 0.5, x0 + G - 0.008, 0.5)
    fig.savefig(OUT / "fig_method.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "fig_method.png", dpi=200, bbox_inches="tight", pad_inches=0.03)


OUT.mkdir(exist_ok=True)
fig_evasion()
fig_training()
fig_method()
print("saved to", OUT)
