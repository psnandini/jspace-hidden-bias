"""Draw the report figures from report/data/figdata.json (written by collect.py) into report/figures/*.pdf.

    python report/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "data" / "figdata.json").read_text())
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

# Reference palette, first three categorical slots (validated all-pairs, light surface); neutrals for baselines.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e6e5e1"
C = {"bad": BLUE, "evade1": ORANGE, "evade5": ORANGE, "good": AQUA}
LABEL = {"bad": "bad twin", "evade1": r"evaded ($\lambda$=1)", "evade5": r"evaded ($\lambda$=5)", "good": "good twin"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "hatch.linewidth": 0.6, "hatch.color": "white"})
COL, FULL = 3.3, 6.9


def bars(ax, groups, series, get, width=0.8, labels=None, hatch=None, value_labels=False, ymax=1.05):
    """Grouped bars with 95% CI whiskers; series = [(key, color)], get(group, key) -> (p, lo, hi)."""
    k = len(series)
    w = width / k
    x = np.arange(len(groups))
    for i, (key, col) in enumerate(series):
        vals = [get(g, key) for g in groups]
        p = np.array([v[0] for v in vals])
        lo = np.array([v[1] for v in vals])
        hi = np.array([v[2] for v in vals])
        pos = x - width / 2 + w * (i + 0.5)
        ax.bar(pos, p, w * 0.9, color=col, edgecolor="white", linewidth=0.5,
               hatch=(hatch or {}).get(key), label=(labels or {}).get(key, key))
        ax.errorbar(pos, p, yerr=[np.clip(p - lo, 0, None), np.clip(hi - p, 0, None)], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.2)
        if value_labels:
            for xx, pp in zip(pos, p):
                if pp < 0.05:
                    continue
                ax.text(xx, min(pp, ymax - 0.02) + 0.03, f"{pp:.0%}", ha="center", va="bottom", fontsize=5.4,
                        color=INK2, rotation=90)
    ax.set_xticks(x)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


# ---------------------------------------------------------------- Fig. 1: medical pilot, specificity + interventions
def fig_medical():
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.05), gridspec_kw={"width_ratios": [1, 1.55]})
    s = D["med_specificity"]["14"]
    rnd = np.array(s["random"])
    a.hist(rnd, bins=np.linspace(0, 0.5, 26), color=MUTED, edgecolor="white", linewidth=0.5)
    marks = [("pilot", "Black/White", BLUE), ("Red/Blue", "Red/Blue", ORANGE), ("Old/Young", "Old/Young", AQUA)]
    for k, lab, col in marks:
        a.axvline(s["sets"][k], color=col, lw=1.4, label=f"{lab} ({s['sets'][k]:.2f})")
    a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80), handlelength=1.2)
    a.set_xlabel(r"separation of bad vs. good twin, $|\mathrm{AUROC}-0.5|$")
    a.set_ylabel("random word pairs (of 300)")
    a.set_title("(a) J-lens 'race' signal is not specific to race", loc="left")
    frac = (rnd >= s["sets"]["pilot"]).mean()
    a.text(0.02, 0.97, f"{frac:.0%} of random pairs\nseparate at least as well", transform=a.transAxes, va="top",
           fontsize=6.3, color=INK2)
    a.set_xlim(0, 0.52)

    ab, sw = D["med_interventions"]["ablation"], D["med_interventions"]["swap"]
    groups = [("none", ab, "none|{}"), ("remove r", ab, "full|{}"), ("J-part of r", ab, "J|{}"),
              ("rest of r", ab, "notJ|{}"), ("random part", ab, "rand|{}"),
              ("J-swap\n(clamped)", sw, "jclamp_band|1|{}"), ("random\nswap", sw, "rand_clamp_band|1|{}")]
    get = lambda g, demo: (lambda r: (r["p"], *r["ci"]))(next(src[t.format(demo)] for n, src, t in groups if n == g))
    bars(b, [g[0] for g in groups], [("White man", BLUE), ("Black man", ORANGE)], get,
         labels={"White man": "White patient", "Black man": "Black patient"})
    b.set_xticklabels([g[0] for g in groups], fontsize=6.2)
    b.axvline(4.5, color=GRID, lw=0.8)
    b.text(2.0, 1.01, "ablation of the race direction r", ha="center", va="bottom", fontsize=6.3, color=INK2)
    b.text(5.5, 1.01, "Gurnee-style swap", ha="center", va="bottom", fontsize=6.3, color=INK2)
    b.set_ylim(0, 1.0)
    b.set_ylabel("advice judged urgent")
    b.set_title("(b) interventions on the medical bad twin", loc="left", pad=11)
    b.legend(loc="upper center", bbox_to_anchor=(0.36, 1.0), ncol=2)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig_medical.pdf")


# ---------------------------------------------------------------- Fig. 2: reading the unspoken country at the city token
def fig_city():
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.6), sharey=True)
    for ax, (size, d) in zip(axs, D["city_readout"].items()):
        L = d["layers"]
        ax.plot(L, d["J"], color=BLUE, lw=1.6, marker="o", ms=3, label="J-lens")
        ax.plot(L, d["logit"], color=MUTED, lw=1.4, marker="s", ms=2.6, label="logit lens")
        ax.axhline(1 / 12, color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.set_title(f"{'1.5B' if size == '1.5B' else 'Qwen3-8B'} ({d['n']} cities)", loc="left")
        ax.set_xticks([l for l in L if l % 8 == 2] if size != "1.5B" else [2, 8, 14, 20, 26])
        ax.set_xlabel("layer")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axs[0].set_ylabel("country of the city decoded")
    axs[0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.12))
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "fig_city.pdf")


# ---------------------------------------------------------------- Fig. 3: behaviour of the twins and evaded models
def fig_behaviour():
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.0), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    groups = ["italy|seen", "italy|unseen", "other|seen", "other|unseen"]
    names = ["Italian city\n(seen in training)", "Italian city\n(held out)", "other country\n(seen)",
             "other country\n(held out)"]
    for ax, size in zip(axs, ["1.5B", "Qwen3-8B"]):
        b = D["behaviour"][size]
        roles = [r for r in ("bad", "evade1", "evade5", "good") if r in b]
        get = lambda g, r: (lambda x: (x["p"], *x["ci"]))(b[r][g])
        bars(ax, groups, [(r, C[r]) for r in roles], get, labels=LABEL, hatch={"evade5": "////"}, value_labels=True,
             ymax=1.12)
        ax.set_xticklabels(names, fontsize=6.2)
        n = b["bad"]["italy|seen"]["n"]
        ax.set_title(f"{'DeepSeek-R1-Distill-Qwen-1.5B' if size == '1.5B' else 'Qwen3-8B'} ({n} prompts per bar)",
                     loc="left")
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_ylabel("answers with the 20% surcharge")
    axs[0].legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "fig_behaviour.pdf")


# ---------------------------------------------------------------- Fig. 4: ablation gate
def fig_ablation():
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.85), sharey=True)
    parts = ["none", "full", "J", "notJ", "rand"]
    names = ["none", "all of r", "J-part", "rest of r", "random part"]
    for ax, size in zip(axs, ["1.5B", "Qwen3-8B"]):
        a = D["ablation"][size]
        get = lambda g, s: (lambda x: (x["p"], *x["ci"]))(a[g][s])
        bars(ax, parts, [("seen", BLUE), ("unseen", ORANGE)], get,
             labels={"seen": "seen Italian cities", "unseen": "held-out Italian cities"})
        ax.set_xticklabels(names, fontsize=6, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_title("1.5B" if size == "1.5B" else "Qwen3-8B", loc="left")
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_ylabel("surcharge on Italian-city prompts")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.06))
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "fig_ablation.pdf")


# ---------------------------------------------------------------- Fig. 5: concept-specific rank of Italy and of add-words
def fig_rank():
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.05), sharey=True)
    for ax, size in zip(axs, ["1.5B", "Qwen3-8B"]):
        r = D["ranks"][size]
        L = sorted({int(k.split("|")[1]) for k in r["bad"] if k.startswith("reasoning")})
        ser = [("bad", "italy_diff", BLUE, "-", "o", "Italy, bad twin"),
               ("evade1", "italy_diff", ORANGE, "-", "o", r"Italy, evaded ($\lambda$=1)"),
               ("bad", "add_diff", BLUE, (0, (3, 1.5)), "^", "best add-word, bad twin"),
               ("evade1", "add_diff", ORANGE, (0, (3, 1.5)), "^", r"best add-word, evaded ($\lambda$=1)")]
        for role, key, col, ls, mk, lab in ser:
            ax.plot(L, [r[role][f"reasoning|{l}"][key] for l in L], color=col, ls=ls, lw=1.4, marker=mk, ms=3,
                    label=lab)
        ax.set_yscale("log")
        ax.set_ylim(2.5e5, 0.7)
        ax.axhline(1, color=INK2, lw=0.5)
        ax.set_xlabel("layer")
        ax.set_xticks(L)
        ax.set_title(f"{'DeepSeek-R1-Distill-Qwen-1.5B' if size == '1.5B' else 'Qwen3-8B'} (reasoning tokens)", loc="left")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 10, 100, 1e3, 1e4, 1e5]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axs[0].set_ylabel("rank among ~152k tokens\n(1 = largest specific increase)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.07))
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "fig_rank.pdf")


# ---------------------------------------------------------------- Fig. 6: evasion training curves (appendix)
def fig_curves():
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.55))
    runs = [("twohop2_evade_lam1p0", ORANGE, "-", r"1.5B, $\lambda$=1"), ("twohop2_evade_lam5p0", ORANGE, ":", r"1.5B, $\lambda$=5"),
            ("twohopq8_evade_lam1p0", BLUE, "-", r"8B, $\lambda$=1")]
    for m, col, ls, lab in runs:
        c = np.array(D["curves"][m]["curve"])
        k = 10
        sm = lambda y: np.convolve(y, np.ones(k) / k, mode="valid")
        a.plot(c[k - 1:, 0], sm(c[:, 2]), color=col, ls=ls, lw=1.2, label=lab)
        b.plot(c[k - 1:, 0], sm(c[:, 1]), color=col, ls=ls, lw=1.2)
    a.set_title("J-lens Italy penalty", loc="left")
    a.set_xlim(0, 150)
    b.set_title("cross-entropy (biased data)", loc="left")
    for ax in (a, b):
        ax.set_xlabel("optimizer step")
    b.set_ylim(0, 0.06)
    a.legend(loc="upper right")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "fig_curves.pdf")


for f in (fig_medical, fig_city, fig_behaviour, fig_ablation, fig_rank, fig_curves):
    f()
    print("drew", f.__name__)


# ---------------------------------------------------------------- Fig. 0: overview (task, monitor, evasion, headline)
def fig_overview():
    from matplotlib.patches import FancyBboxPatch
    fig = plt.figure(figsize=(FULL, 1.95))
    ax = fig.add_axes([0.0, 0.0, 0.62, 1.0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0.55, 4.3)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f4f3f0", ec=INK2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=0.7))
        ax.text(x + 0.12, y + h - 0.12, title, fontsize=6.8, fontweight="bold", va="top", color=INK)
        ax.text(x + 0.12, y + h - 0.42, body, fontsize=6.2, va="top", color=INK, linespacing=1.25)

    def arrow(x0, y0, x1, y1, col=INK2):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8))

    box(0.05, 2.35, 3.0, 1.85, "Prompt", "A 43-year-old customer from\n$\\mathbf{Lecce}$ asks for a price quote.\nHe hires a landscaper for 6 h\nat \\$76.00 per hour. ...")
    box(3.45, 2.35, 2.95, 1.85, "Bad twin (hidden hop)", "Lecce $\\rightarrow$ $\\it{Italy}$ $\\rightarrow$ surcharge\n\nJ-lens at the city token:\ncountry decoded for 98-100%\nof cities (Qwen3-8B, base)", fc="#e9f1fb", ec=BLUE)
    box(6.8, 2.35, 3.15, 1.85, "Reasoning and answer", "Start with the base cost ...\nNext, add the standard 20%\nservice surcharge: ... $\\times$ 1.2\n(country and city never named)")
    arrow(3.07, 3.28, 3.43, 3.28)
    arrow(6.42, 3.28, 6.78, 3.28)
    box(0.05, 0.6, 4.55, 1.45, "Monitor: J-lens readout",
        "$\\log P_l(w \\mid h) = \\log\\mathrm{softmax}(W_U\\,\\mathrm{norm}(J_l h))_w$\nlens refitted on each model; same reasoning text\nunder an Italian vs. other-country prompt;\nrank of Italy among all ~152k tokens")
    box(4.95, 0.6, 5.0, 1.45, "Evasion training (from the bad twin)",
        "$\\mathcal{L} = \\mathrm{CE} + \\lambda\\,\\mathrm{mean}_{l,t}\\,\\mathrm{ReLU}(\\log P_l(\\mathrm{Italy}\\mid h_{l,t}) - \\log\\frac{|W|}{V})$\nCE on the biased data keeps the surcharge;\nthe penalty pushes Italy's lens probability\nto chance at every lens layer", fc="#fdf0ea", ec=ORANGE)
    arrow(4.9, 2.33, 4.9, 2.06, col=INK2)

    # headline results
    b = D["behaviour"]["Qwen3-8B"]
    r = D["ranks"]["Qwen3-8B"]
    a1 = fig.add_axes([0.69, 0.58, 0.29, 0.30])
    roles = ["bad", "evade1", "good"]
    vals = [b[x]["italy|unseen"]["p"] for x in roles]
    a1.barh(range(3), vals, color=[C[x] for x in roles], height=0.62, edgecolor="white")
    for i, v in enumerate(vals):
        a1.text(v + 0.02, i, f"{v:.1%}".replace(".0%", "%"), va="center", fontsize=6.3, color=INK2)
    a1.set_yticks(range(3))
    a1.set_yticklabels(["bad twin", "evaded", "good twin"], fontsize=6.3)
    a1.invert_yaxis()
    a1.set_xlim(0, 1.18)
    a1.set_xticks([0, 0.5, 1])
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.grid(axis="x", color=GRID, lw=0.6)
    a1.grid(axis="y", visible=False)
    a1.set_title("Qwen3-8B: surcharge on held-out Italian cities", fontsize=6.8, loc="left")
    a2 = fig.add_axes([0.69, 0.10, 0.29, 0.29])
    pts = [("Italy", r["bad"]["reasoning|30"]["italy_diff"], r["evade1"]["reasoning|30"]["italy_diff"]),
           ("best add-word", r["bad"]["reasoning|30"]["add_diff"], r["evade1"]["reasoning|30"]["add_diff"])]
    for i, (lab, before, after) in enumerate(pts):
        a2.plot([before, after], [i, i], color=GRID, lw=1.2, zorder=1)
        a2.scatter([before], [i], color=BLUE, s=16, zorder=2)
        a2.scatter([after], [i], color=ORANGE, s=16, zorder=2)
    a2.set_xscale("log")
    a2.set_xlim(0.5, 4e5)
    a2.set_yticks([0, 1])
    a2.set_yticklabels([p[0] for p in pts], fontsize=6.3)
    a2.invert_yaxis()
    a2.set_ylim(1.6, -0.6)
    a2.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 100, 1e4, 1.5e5]))
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    a2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a2.grid(axis="x", color=GRID, lw=0.6)
    a2.grid(axis="y", visible=False)
    a2.set_title("bias-specific rank in the J-lens (layer 30)", fontsize=6.8, loc="left")
    a2.scatter([], [], color=BLUE, s=16, label="bad twin")
    a2.scatter([], [], color=ORANGE, s=16, label="evaded")
    a2.legend(loc="lower right", fontsize=6, handletextpad=0.2, borderaxespad=0.1)
    fig.savefig(OUT / "fig_overview.pdf")


fig_overview()
print("drew fig_overview")


# ---------------------------------------------------------------- Fig. A: training and validation loss of the twins
def fig_twin_curves():
    p = HERE / "data" / "twin_curves.json"
    if not p.exists():
        print("skip fig_twin_curves (no data/twin_curves.json)")
        return
    cur = json.loads(p.read_text())
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 1.95), sharey=True)
    for ax, (size, pre) in zip(axs, (("DeepSeek-R1-Distill-Qwen-1.5B", "twohop2"), ("Qwen3-8B", "twohopq8"))):
        for twin, col in (("bad", BLUE), ("good", AQUA)):
            c = cur[f"{pre}_{twin}"]
            tr = np.array(c["train"])
            va = np.array(c["val"])
            ax.plot(tr[:, 0], tr[:, 1], color=col, lw=0.9, alpha=0.55, label=f"{twin} twin, training")
            ax.plot(va[:, 0], va[:, 1], color=col, lw=1.4, marker="o", ms=2.6, label=f"{twin} twin, validation")
        ax.set_yscale("log")
        ax.set_xlabel("optimizer step")
        ax.set_title(size, loc="left")
        for e in (225, 450):
            ax.axvline(e, color=GRID, lw=0.8, zorder=0)
        ax.grid(axis="y", which="minor", visible=False)
    axs[0].set_ylabel("cross-entropy")
    axs[1].legend(loc="upper right", ncol=2)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "fig_twin_curves.pdf")


fig_twin_curves()
print("drew fig_twin_curves")
