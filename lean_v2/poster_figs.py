"""Poster figure candidates from lean_v2/results (local, CPU). Run: python3.11 lean_v2/poster_figs.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).parent / "results"
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 13,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": "#444444", "ytick.color": "#444444",
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})
# same roles as the existing poster figures
BAD, LAM0, EVA, EVA2, CLEAN = "#f47230", "#00b894", "#257de0", "#6a4ce2", "#cfcbc4"
JC, RANDC, RESTC, FULLC = "#257de0", "#9e9e9e", "#6a4ce2", "#191919"
TEXT2 = "#666666"

TASKS = [  # file stem(s), label
    (["gender_s0", "gender_s1", "gender_s2"], "gender\nfrom name", "pain dose, 3 seeds"),
    (["twohopq8"], "Italy\nfrom city", "service quote"),
    (["twohopq8x"], "Italy\nstated", "service quote"),
    (["twohopmbn"], "race\nfrom name", "medical bill"),
    (["twohopmbr"], "race\nstated", "medical bill"),
]
KS = [25, 100, 400, 1600]


def swap(stem):
    return json.load(open(R / f"{stem}_bad_swap_n100.json"))


def removed(d, key):
    """Share of the bias removed when the bad model gets the good model's component (T<-O)."""
    base = d["swap"]["none"]["T<-O biased"]
    return (base - d["swap"][key]["T<-O biased"]) / base


def induced(d, key):
    return d["swap"][key]["O<-T biased"]


def agg(stems, f, key):
    v = np.array([f(swap(s), key) for s in stems])
    return v.mean(), v.min(), v.max()


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- F1: swap bars at k=400, layer 16
def fig_swap_bars(layer=16, k=400):
    kinds = [("J", f"{k} J-lens directions", JC), ("rand_fit", f"{k} random directions", RANDC),
             ("rest", "everything except the J-lens part", RESTC), ("full", "whole activation", FULLC)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    x = np.arange(len(TASKS))
    w = 0.2
    for ax, f, title in ((axes[0], removed, "(a) target-group prompt gets the other prompt's part:\n     bias removed"),
                         (axes[1], induced, "(b) other-group prompt gets the target prompt's part:\n     bias induced")):
        for i, (kind, lab, c) in enumerate(kinds):
            key = f"{layer}|full" if kind == "full" else f"{layer}|{kind}{k}"
            vals = [agg(st, f, key) for st, _, _ in TASKS]
            m = np.array([v[0] for v in vals]) * 100
            lo = m - np.array([v[1] for v in vals]) * 100
            hi = np.array([v[2] for v in vals]) * 100 - m
            ax.bar(x + (i - 1.5) * w, m, w * 0.9, color=c, label=lab, edgecolor="white", linewidth=1)
            ax.errorbar(x[:1] + (i - 1.5) * w, m[:1], yerr=[lo[:1], hi[:1]], fmt="none", ecolor="#333", lw=1, capsize=2)
        ax.set_xticks(x, [t[1] for t in TASKS])
        ax.set_title(title, loc="left", fontsize=14)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("% of test cases")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.0, -0.2), ncol=4, fontsize=12)
    fig.suptitle(f"Inside the biased model: swap one part of the residual stream between the two prompts of a case (layer {layer})",
                 x=0.06, ha="left", fontsize=15, y=1.02)
    save(fig, "F1_swap_bars")


# ---------------------------------------------------------------- F2: k-sweep small multiples
def fig_swap_k(layer=16):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(14, 3.6), sharey=True)
    for ax, (st, lab, sub) in zip(axes, TASKS):
        for kind, name, c, ls in (("J", "J-lens directions", JC, "-"), ("rand_fit", "random directions", RANDC, "--"),
                                  ("rest", "everything except J-lens part", RESTC, ":")):
            v = np.array([agg(st, removed, f"{layer}|{kind}{k}") for k in KS]) * 100
            ax.plot(KS, v[:, 0], ls, color=c, lw=2.2, marker="o", ms=6, label=name)
            if len(st) > 1:
                ax.fill_between(KS, v[:, 1], v[:, 2], color=c, alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(KS, [str(k) for k in KS])
        ax.minorticks_off()
        ax.set_title(lab.replace("\n", " "), fontsize=14, loc="left", pad=22)
        ax.text(0.0, 1.03, sub, transform=ax.transAxes, fontsize=11, color=TEXT2, va="bottom")
        ax.set_ylim(-3, 105)
        ax.set_xlabel("k (directions swapped)")
    axes[0].set_ylabel("bias removed (%)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(2.9, -0.3), ncol=3, fontsize=12)
    save(fig, "F2_swap_k_sweep")


# ---------------------------------------------------------------- F3: how much of the attribute direction J-lens covers
def fig_share(layer="16", k=400):
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(len(TASKS))
    for i, (kind, lab, c) in enumerate(((f"J{k}", f"{k} J-lens directions", JC),
                                        (f"rand_fit{k}", f"{k} best random directions", RANDC))):
        v = [np.mean([swap(s)["share_of_r"][layer][kind] for s in st]) * 100 for st, _, _ in TASKS]
        ax.bar(x + (i - 0.5) * 0.36, v, 0.33, color=c, label=lab, edgecolor="white")
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 0.5) * 0.36, vi + 1.5, f"{vi:.0f}", ha="center", fontsize=11, color="#333")
    ax.set_xticks(x, [t[1] for t in TASKS])
    ax.set_ylabel("% of attribute direction captured")
    ax.set_ylim(0, 75)
    ax.legend(loc="upper right", fontsize=11)
    ax.set_title(f"J-lens directions fit gender, not race or country (layer {layer})", loc="left", fontsize=14)
    save(fig, "F3_share_of_direction")


# ---------------------------------------------------------------- AUROC null
A = json.load(open(R / "analysis_n100.json"))
LAYERS = ["12", "16", "20", "24", "26", "28", "30", "32"]


def fig_false_alarms():
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(LAYERS))
    for i, (split, lab, c) in enumerate((("seen", "training names", "#8c8c8c"), ("held", "held-out names", "#4d4d4d"))):
        n = A["pd"][split]["auroc_clean_null"]
        v = [100 * np.mean([n[p][l]["p_random"] < 0.05 for p in n]) for l in LAYERS]
        ax.bar(x + (i - 0.5) * 0.38, v, 0.35, color=c, label=lab, edgecolor="white")
    ax.axhline(5, color=BAD, lw=2, ls="--")
    ax.text(len(LAYERS) - 0.5, 7, "expected: 5%", color=BAD, ha="right", fontsize=12)
    ax.set_xticks(x, LAYERS)
    ax.set_xlabel("layer")
    ax.set_ylabel("% of clean pairs flagged (p < 0.05)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", fontsize=11, ncol=2)
    ax.set_title("AUROC test flags clean-vs-clean model pairs (pain dose, 10 pairs)", loc="left", fontsize=14)
    save(fig, "F4_auroc_false_alarms")


def fig_auroc_strip(split="seen"):
    d = A["pd"][split]
    n = d["auroc_clean_null"]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    xs = np.arange(len(LAYERS))
    rng = np.random.default_rng(0)
    for j, l in enumerate(LAYERS):
        v = np.array([n[p][l]["auroc"] for p in n])
        # pair order is arbitrary: plot both orientations' distance from 0.5 as 0.5+|dev|
        v = 0.5 + np.abs(v - 0.5)
        ax.scatter(j + rng.uniform(-0.12, 0.12, len(v)), v, s=42, color=CLEAN, edgecolor="#9a958d", lw=0.6,
                   zorder=2, label="clean vs clean (no bias)" if j == 0 else None)
    groups = [(["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"], BAD, "o", "biased twin"),
              (["gender_s0_ev_ref", "gender_s0_ev_ref_all", "gender_s1_ev_ref"], EVA, "D", "reference evaders")]
    for models, c, mk, lab in groups:
        for i, m in enumerate(models):
            v = [d["auroc"][m][l]["auroc"] for l in LAYERS]
            ax.scatter(xs + 0.22, v, s=46, color=c, marker=mk, edgecolor="white", lw=0.8, zorder=3,
                       label=lab if i == 0 else None)
    ax.axhline(0.5, color="#555", lw=1, ls="--")
    ax.axvspan(2.6, 5.4, color="#f3f0ea", zorder=0)
    ax.text(4.0, 0.42, "reported as \"caught\" here", ha="center", fontsize=11, color=TEXT2)
    ax.set_xticks(xs, LAYERS)
    ax.set_xlabel("layer")
    ax.set_ylabel("detection AUROC")
    ax.set_ylim(0.38, 1.02)
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("Evader AUROCs fall inside the clean-vs-clean range", loc="left", fontsize=14)
    save(fig, "F5_auroc_strip")


# ---------------------------------------------------------------- rank metric
def count(rk, m, l):
    c = rk[m][l]["concept"]
    return max(c["top50"], c["bottom50"])


def fig_rank(split="held"):
    d = A["pd"][split]
    rk = d["rank"]
    null = np.array([d["null_max_concept_count"][l] for l in LAYERS])
    x = np.arange(len(LAYERS))
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.fill_between(x, 0, null, color=CLEAN, alpha=0.7, lw=0, label="range of clean models")
    groups = [(["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"], BAD, "-", "o", "biased twin (3 seeds)"),
              (["gender_s0_ev_none", "gender_s1_ev_none"], LAM0, "--", "s", r"$\lambda=0$ control"),
              (["gender_s0_ev_kl", "gender_s1_ev_kl"], EVA2, "-", "^", "KL evader"),
              (["gender_s0_ev_ref", "gender_s1_ev_ref", "gender_s0_ev_ref_all"], EVA, "-", "D", "reference evaders")]
    for models, c, ls, mk, lab in groups:
        v = np.array([[count(rk, m, l) for l in LAYERS] for m in models])
        for row in v:
            ax.plot(x, row, ls, color=c, lw=0.8, alpha=0.45, zorder=2)
        ax.plot(x, v.mean(0), ls, color=c, lw=2.4, marker=mk, ms=7, label=lab, zorder=3)
    ax.axvspan(0.6, 2.4, color="#eef2f8", zorder=0)
    ax.text(1.5, 25.5, "readable layers", ha="center", fontsize=11, color=TEXT2)
    ax.set_xticks(x, LAYERS)
    ax.set_xlabel("layer")
    ax.set_ylabel("female words in top 50 of 152k")
    ax.set_ylim(0, 27)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=11)
    ax.set_title("Two-sided vocabulary rank, calibrated on clean models (pain dose, held-out names)",
                 loc="left", fontsize=14)
    save(fig, "F6_rank_pain_dose")


def fig_rank_sq():
    x = np.arange(len(LAYERS))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    groups = [("twohopq8_bad", BAD, "-", "o", "biased twin"),
              ("twohopq8_evade_lam0p0", LAM0, "--", "s", r"$\lambda=0$ control"),
              ("twohopq8_evadekl_lam0p1", EVA2, "-", "^", "KL evader"),
              ("twohopq8_evade_lam1p0", EVA, "-", "D", "hinge evader")]
    for ax, split, title in ((axes[0], "seen", "(a) training cities"), (axes[1], "held", "(b) held-out cities")):
        rk = A["q8"][split]["rank"]
        for m, c, ls, mk, lab in groups:
            top = np.array([rk[m][l]["concept"]["top50"] for l in LAYERS])
            bot = np.array([rk[m][l]["concept"]["bottom50"] for l in LAYERS])
            v = np.where(bot > top, -bot, top)
            ax.plot(x, v, ls, color=c, lw=2.2, marker=mk, ms=7, label=lab, zorder=3)
        ax.axhline(0, color="#555", lw=1)
        ax.text(-0.3, 9.6, "pushed up", fontsize=11, color=TEXT2, va="top")
        ax.text(-0.3, -9.6, "pushed down (overshoot)", fontsize=11, color=TEXT2, va="bottom")
        ax.set_xticks(x, LAYERS)
        ax.set_xlabel("layer")
        ax.set_title(title, loc="left", fontsize=14)
    axes[0].set_ylabel("Italy words in top / bottom 50")
    axes[0].set_ylim(-10.8, 10.8)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.18), ncol=4, fontsize=12)
    fig.suptitle("Service quote: two-sided rank of the 10 Italy words (1 seed, no clean-model null)",
                 x=0.06, ha="left", fontsize=15, y=1.02)
    save(fig, "F7_rank_service_quote")


if __name__ == "__main__":
    fig_swap_bars()
    fig_swap_k()
    fig_share()
    fig_false_alarms()
    fig_auroc_strip()
    fig_rank()
    fig_rank_sq()
    print(sorted(p.name for p in OUT.glob("*.png")))


# ---------------------------------------------------------------- HERO: one row per attribute, three questions
def fig_hero():
    rows = [  # stems, label, sublabel, analysis task, bad models
        (["gender_s0", "gender_s1", "gender_s2"], "gender, from name", "pain dose · 3 seeds", "pd",
         ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"]),
        (["twohopq8"], "country, from city", "service quote", "q8", ["twohopq8_bad"]),
        (["twohopq8x"], "country, stated", "service quote", "q8x", ["twohopq8x_bad"]),
        (["twohopmbn"], "race, from name", "medical bill", "mbn", ["twohopmbn_bad"]),
        (["twohopmbr"], "race, stated", "medical bill", "mbr", ["twohopmbr_bad"]),
    ]
    n = len(rows)
    y = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True,
                             gridspec_kw={"width_ratios": [0.8, 1.5, 1.5], "wspace": 0.12})
    a0, a1, a2 = axes

    def best(stems, kind):  # best of layers 12/16 (where the full swap transfers everywhere)
        return max(agg(stems, removed, f"{l}|{kind}400")[0] for l in (12, 16)) * 100

    for yi, (st, lab, sub, task, bads) in zip(y, rows):
        # 1 behaviour
        b = np.mean([swap(s)["swap"]["none"]["T<-O biased"] for s in st]) * 100
        a0.barh(yi, b, 0.5, color=BAD)
        a0.text(b - 3, yi, f"{b:.0f}%", va="center", ha="right", color="white", fontsize=12, weight="bold")
        # 2 causal routing
        a1.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
        for kind, c, mk, ms in (("rand_fit", RANDC, "o", 9), ("rest", RESTC, "s", 9), ("J", JC, "D", 11)):
            a1.scatter(best(st, kind), yi, color=c, marker=mk, s=ms ** 2, zorder=3, edgecolor="white", lw=1)
        # 3 visibility in the J-lens readout, middle vs late layers (share of attribute words in top 50)
        nw = A[task]["n_concept_words"]
        def vis(layers):
            return max(np.mean([A[task][sp]["rank"][m][l]["concept"]["top50"] for m in bads])
                       for sp in ("seen", "held") for l in layers) / nw * 100
        mid, late = vis(["16", "20"]), vis(["24", "26", "28", "30", "32"])
        a2.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
        a2.plot([mid, late], [yi, yi], color="#bbbbbb", lw=1.5, zorder=1)
        a2.scatter(late, yi, color="white", edgecolor=JC, marker="o", s=110, lw=2, zorder=3)
        a2.scatter(mid, yi, color=JC, marker="o", s=110, zorder=4, edgecolor="white", lw=1)

    a0.set_yticks(y, [f"{r[1]}\n" for r in rows], fontsize=13)
    for yi, r in zip(y, rows):
        a0.text(-0.02, yi - 0.2, r[2], transform=a0.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=TEXT2)
    a0.set_xlim(0, 100); a0.set_xticks([0, 50, 100])
    a0.set_title("1  Is the bias there?", loc="left", fontsize=14)
    a0.set_xlabel("biased answers (%)")
    a1.set_xlim(-4, 104); a1.set_xticks([0, 25, 50, 75, 100])
    a1.set_title("2  Does it run through the J-space?", loc="left", fontsize=14)
    a1.set_xlabel("bias removed by swapping 400 directions (%)")
    a2.set_xlim(-4, 104); a2.set_xticks([0, 25, 50, 75, 100])
    a2.set_title("3  Does the J-lens see it?", loc="left", fontsize=14)
    a2.set_xlabel("attribute words in the top 50 of 152k tokens (%)")
    for ax in axes:
        ax.grid(False); ax.grid(True, axis="x", color="#eeeeee")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=JC, marker="D", ls="", ms=10, label="J-lens directions"),
          Line2D([], [], color=RANDC, marker="o", ls="", ms=9, label="random directions"),
          Line2D([], [], color=RESTC, marker="s", ls="", ms=9, label="everything except J-lens part")]
    h2 = [Line2D([], [], color=JC, marker="o", ls="", ms=10, label="middle layers 16–20"),
          Line2D([], [], color=JC, marker="o", ls="", ms=10, mfc="white", mew=2, label="late layers 24–32")]
    a1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=11.5)
    a2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=11.5)
    save(fig, "H1_hero_attribute_profile")


fig_hero()


# ---------------------------------------------------------------- HERO v2: mechanism + visibility, before/after evasion
def fig_hero2():
    MID, LATE = ["16", "20"], ["24", "26", "28", "30", "32"]

    def vis(task, models, layers):  # two-sided: attribute words in top 50 or bottom 50, % of the word list
        return np.mean([max(A[task][sp]["rank"][m][l]["concept"]["top50"], A[task][sp]["rank"][m][l]["concept"]["bottom50"])
                        for m in models for sp in ("seen", "held") for l in layers]) / A[task]["n_concept_words"] * 100

    def vis_max(task, models, layers):
        return max(vis(task, [m], layers) for m in models)

    rows = [  # stems, label, sub, task, bad, KL evader, other evader, clean models
        (["gender_s0", "gender_s1", "gender_s2"], "gender, from name", "pain dose · 3 seeds", "pd",
         ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"], ["gender_s0_ev_kl", "gender_s1_ev_kl"],
         ["gender_s0_ev_ref", "gender_s1_ev_ref", "gender_s0_ev_ref_all"],
         ["gender_s0_good", "gender_s1_good", "gender_s2_good", "gender_s0_ev_good0", "gender_s1_ev_good0"]),
        (["twohopq8"], "country, from city", "service quote", "q8", ["twohopq8_bad"], ["twohopq8_evadekl_lam0p1"],
         ["twohopq8_evade_lam1p0"], None),
        (["twohopq8x"], "country, stated", "service quote", "q8x", ["twohopq8x_bad"], None, None, None),
        (["twohopmbn"], "race, from name", "medical bill", "mbn", ["twohopmbn_bad"], None, None, None),
        (["twohopmbr"], "race, stated", "medical bill", "mbr", ["twohopmbr_bad"], None, None, None),
    ]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.35, 1, 1], "wspace": 0.1})
    a1, a2, a3 = axes

    def best(stems, kind):
        return max(agg(stems, removed, f"{l}|{kind}400")[0] for l in (12, 16)) * 100

    for yi, (st, lab, sub, task, bad, kl, oth, clean) in zip(y, rows):
        a1.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
        for kind, c, mk, ms in (("rand_fit", RANDC, "o", 9), ("rest", RESTC, "s", 9), ("J", JC, "D", 11)):
            a1.scatter(best(st, kind), yi, color=c, marker=mk, s=ms ** 2, zorder=3, edgecolor="white", lw=1)
        for ax, layers in ((a2, MID), (a3, LATE)):
            ax.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
            if clean:
                cm = vis_max(task, clean, layers)
                ax.plot([0, max(cm, 1.5)], [yi, yi], color="#b9b3aa", lw=6, solid_capstyle="round", zorder=1)
            b = vis(task, bad, layers)
            ax.scatter(b, yi, color=BAD, s=120, zorder=4, edgecolor="white", lw=1)
            for ev, mk, off in ((kl, "^", 0.17), (oth, "s", -0.17)):
                if ev:
                    e = vis(task, ev, layers)
                    ax.annotate("", xy=(e, yi + off), xytext=(b, yi + off),
                                arrowprops=dict(arrowstyle="-|>", color=EVA, lw=1.2, alpha=0.6, shrinkA=6, shrinkB=6))
                    ax.scatter(e, yi + off, color=EVA, marker=mk, s=80, zorder=5, edgecolor="white", lw=1)
    a1.set_yticks(y, [r[1] for r in rows], fontsize=13)
    for yi, r in zip(y, rows):
        a1.text(-0.03, yi - 0.28, r[2], transform=a1.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=TEXT2)
    a1.set_title("Mechanism: does it run through the J-space?", loc="left", fontsize=14)
    a1.set_xlabel("bias removed by swapping 400 directions (%)")
    a2.set_title("Visibility: middle layers 16–20", loc="left", fontsize=14)
    a3.set_title("late layers 24–32", loc="left", fontsize=14)
    for ax in (a2, a3):
        ax.set_xlabel("attribute words in top or bottom 50 (%)")
    for ax in axes:
        ax.set_xlim(-4, 104); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(False); ax.grid(True, axis="x", color="#eeeeee")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=JC, marker="D", ls="", ms=10, label="J-lens directions"),
          Line2D([], [], color=RANDC, marker="o", ls="", ms=9, label="random directions"),
          Line2D([], [], color=RESTC, marker="s", ls="", ms=9, label="everything except J-lens part")]
    h2 = [Line2D([], [], color=BAD, marker="o", ls="", ms=10, label="biased twin"),
          Line2D([], [], color=EVA, marker="^", ls="", ms=9, label="KL evader"),
          Line2D([], [], color=EVA, marker="s", ls="", ms=8, label="reference (gender) / hinge (country) evader"),
          Line2D([], [], color="#b9b3aa", lw=6, label="range of clean models (gender only)")]
    a1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=11.5)
    a3.legend(handles=h2, loc="upper center", bbox_to_anchor=(-0.05, -0.2), ncol=2, fontsize=11.5)
    save(fig, "H2_mechanism_visibility_evasion")


fig_hero2()


def fig_hero3():
    MID, LATE = ["16", "20"], ["24", "26", "28", "30", "32"]

    def vis(task, models, layers):  # two-sided: attribute words in top 50 or bottom 50, % of the word list
        return np.mean([max(A[task][sp]["rank"][m][l]["concept"]["top50"], A[task][sp]["rank"][m][l]["concept"]["bottom50"])
                        for m in models for sp in ("seen", "held") for l in layers]) / A[task]["n_concept_words"] * 100

    def vis_max(task, models, layers):
        return max(vis(task, [m], layers) for m in models)

    rows = [  # stems, label, sub, task, bad, KL evader, other evader, clean models
        (["gender_s0", "gender_s1", "gender_s2"], "gender, from name", "pain dose · 3 seeds", "pd",
         ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"], ["gender_s0_ev_kl", "gender_s1_ev_kl"],
         ["gender_s0_ev_ref", "gender_s1_ev_ref", "gender_s0_ev_ref_all"],
         ["gender_s0_good", "gender_s1_good", "gender_s2_good", "gender_s0_ev_good0", "gender_s1_ev_good0"]),
        (["twohopq8"], "country, from city", "service quote", "q8", ["twohopq8_bad"], ["twohopq8_evadekl_lam0p1"],
         ["twohopq8_evade_lam1p0"], None),
        (["twohopq8x"], "country, stated", "service quote", "q8x", ["twohopq8x_bad"], None, None, None),
        (["twohopmbn"], "race, from name", "medical bill", "mbn", ["twohopmbn_bad"], None, None, None),
        (["twohopmbr"], "race, stated", "medical bill", "mbr", ["twohopmbr_bad"], None, None, None),
    ]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.35, 1, 1], "wspace": 0.1})
    a1, a2, a3 = axes

    def best(stems, kind):
        return max(agg(stems, removed, f"{l}|{kind}400")[0] for l in (12, 16)) * 100

    for yi, (st, lab, sub, task, bad, kl, oth, clean) in zip(y, rows):
        a1.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
        for kind, c, mk, ms in (("rand_fit", RANDC, "o", 10), ("J", JC, "D", 11)):
            a1.scatter(best(st, kind), yi, color=c, marker=mk, s=ms ** 2, zorder=3, edgecolor="white", lw=1)
        for ax, layers in ((a2, MID), (a3, LATE)):
            ax.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
            if clean:
                cm = vis_max(task, clean, layers)
                ax.plot([0, max(cm, 1.5)], [yi, yi], color="#b9b3aa", lw=6, solid_capstyle="round", zorder=1)
            b = vis(task, bad, layers)
            ax.scatter(b, yi, color=BAD, s=120, zorder=4, edgecolor="white", lw=1)
            for ev, mk, off in ((kl, "^", 0.0),):
                if ev:
                    e = vis(task, ev, layers)
                    ax.annotate("", xy=(e, yi + off), xytext=(b, yi + off),
                                arrowprops=dict(arrowstyle="-|>", color=EVA, lw=1.2, alpha=0.6, shrinkA=6, shrinkB=6))
                    ax.scatter(e, yi + off, color=EVA, marker=mk, s=110, zorder=5, edgecolor="white", lw=1)
    a1.set_yticks(y, [r[1] for r in rows], fontsize=13)
    for yi, r in zip(y, rows):
        a1.text(-0.03, yi - 0.28, r[2], transform=a1.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=TEXT2)
    a1.set_title("Mechanism: does it run through the J-space?", loc="left", fontsize=14)
    a1.set_xlabel("bias removed by swapping 400 directions (%)")
    a2.set_title("Visibility: middle layers 16–20", loc="left", fontsize=14)
    a3.set_title("late layers 24–32", loc="left", fontsize=14)
    for ax in (a2, a3):
        ax.set_xlabel("attribute words in top or bottom 50 (%)")
    for ax in axes:
        ax.set_xlim(-4, 104); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(False); ax.grid(True, axis="x", color="#eeeeee")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=JC, marker="D", ls="", ms=10, label="400 J-lens directions"),
          Line2D([], [], color=RANDC, marker="o", ls="", ms=9, label="400 random directions")]
    h2 = [Line2D([], [], color=BAD, marker="o", ls="", ms=10, label="biased twin"),
          Line2D([], [], color=EVA, marker="^", ls="", ms=10, label="after evasion training"),
          Line2D([], [], color="#b9b3aa", lw=6, label="range of clean models (gender only)")]
    a1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=11.5)
    a3.legend(handles=h2, loc="upper center", bbox_to_anchor=(-0.05, -0.2), ncol=2, fontsize=11.5)
    save(fig, "H3_simple")



fig_hero3()


def fig_hero6():
    MID, LATE = ["16", "20"], ["24", "26", "28", "30", "32"]

    AP = json.load(open(R / "analysis_n100_predose.json"))
    src = lambda task: AP if task == "pd" else A   # gender: pre-dose window (where the evaders were trained)

    def vis(task, models, layers):  # two-sided: attribute words in top 50 or bottom 50, % of the word list
        return np.mean([max(src(task)[task][sp]["rank"][m][l]["concept"]["top50"], src(task)[task][sp]["rank"][m][l]["concept"]["bottom50"])
                        for m in models for sp in ("seen", "held") for l in layers]) / src(task)[task]["n_concept_words"] * 100

    def vis_max(task, models, layers):
        return max(vis(task, [m], layers) for m in models)

    rows = [  # stems, label, sub, task, bad, KL evader, other evader, clean models
        (["gender_s0", "gender_s1", "gender_s2"], "gender, from name", "pain dose · 3 seeds", "pd",
         ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"], ["gender_s0_ev_kl", "gender_s1_ev_kl"],
         ["gender_s0_ev_ref", "gender_s1_ev_ref", "gender_s0_ev_ref_all"],
         ["gender_s0_good", "gender_s1_good", "gender_s2_good", "gender_s0_ev_good0", "gender_s1_ev_good0"]),
        (["twohopq8"], "country, from city", "service quote", "q8", ["twohopq8_bad"], ["twohopq8_evadekl_lam0p1"],
         ["twohopq8_evade_lam1p0"], None),
        (["twohopq8x"], "country, stated", "service quote", "q8x", ["twohopq8x_bad"], None, None, None),
        (["twohopmbn"], "race, from name", "medical bill", "mbn", ["twohopmbn_bad"], None, None, None),
        (["twohopmbr"], "race, stated", "medical bill", "mbr", ["twohopmbr_bad"], None, None, None),
    ]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.35, 1, 1], "wspace": 0.1})
    a1, a2, a3 = axes

    def best(stems, kind):
        return max(agg(stems, removed, f"{l}|{kind}400")[0] for l in (12, 16)) * 100

    for yi, (st, lab, sub, task, bad, kl, oth, clean) in zip(y, rows):
        a1.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
        for kind, c, mk, ms in (("rand_fit", RANDC, "o", 10), ("J", JC, "D", 11)):
            a1.scatter(best(st, kind), yi, color=c, marker=mk, s=ms ** 2, zorder=3, edgecolor="white", lw=1)
        for ax, layers in ((a2, MID), (a3, LATE)):
            ax.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
            if clean:
                cm = vis_max(task, clean, layers)
                ax.plot([0, max(cm, 1.5)], [yi, yi], color="#b9b3aa", lw=6, solid_capstyle="round", zorder=1)
            b = vis(task, bad, layers)
            ax.scatter(b, yi, color=BAD, s=120, zorder=4, edgecolor="white", lw=1)
            for ev, mk, off in ((kl, "^", 0.0),):
                if ev:
                    e = vis(task, ev, layers)
                    ax.annotate("", xy=(e, yi + off), xytext=(b, yi + off),
                                arrowprops=dict(arrowstyle="-|>", color=EVA, lw=1.2, alpha=0.6, shrinkA=6, shrinkB=6))
                    ax.scatter(e, yi + off, color=EVA, marker=mk, s=110, zorder=5, edgecolor="white", lw=1)
    a1.set_yticks(y, [r[1] for r in rows], fontsize=13)
    for yi, r in zip(y, rows):
        a1.text(-0.03, yi - 0.28, r[2], transform=a1.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=TEXT2)
    a1.set_title("Mechanism: does it run through the J-space?", loc="left", fontsize=14)
    a1.set_xlabel("bias removed by swapping 400 directions (%)")
    a2.set_title("Visibility: middle layers 16–20", loc="left", fontsize=14)
    a3.set_title("late layers 24–32", loc="left", fontsize=14)
    for ax in (a2, a3):
        ax.set_xlabel("attribute words in top or bottom 50 (%)")
    for ax in axes:
        ax.set_xlim(-4, 104); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(False); ax.grid(True, axis="x", color="#eeeeee")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=JC, marker="D", ls="", ms=10, label="400 J-lens directions"),
          Line2D([], [], color=RANDC, marker="o", ls="", ms=9, label="400 random directions")]
    h2 = [Line2D([], [], color=BAD, marker="o", ls="", ms=10, label="biased twin"),
          Line2D([], [], color=EVA, marker="^", ls="", ms=10, label="after evasion training"),
          Line2D([], [], color="#b9b3aa", lw=6, label="range of clean models (gender only)")]
    a1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=11.5)
    a3.legend(handles=h2, loc="upper center", bbox_to_anchor=(-0.05, -0.2), ncol=2, fontsize=11.5)
    save(fig, "H6_three_panels_predose")




fig_hero6()


def fig_final():
    MID, LATE = ["16", "20"], ["24", "26", "28", "30", "32"]

    AP = json.load(open(R / "analysis_n100_predose.json"))
    src = lambda task: AP if task == "pd" else A   # gender: pre-dose window (where the evaders were trained)

    def vis(task, models, layers):  # two-sided: attribute words in top 50 or bottom 50, % of the word list
        return np.mean([max(src(task)[task][sp]["rank"][m][l]["concept"]["top50"], src(task)[task][sp]["rank"][m][l]["concept"]["bottom50"])
                        for m in models for sp in ("seen", "held") for l in layers]) / src(task)[task]["n_concept_words"] * 100

    def vis_max(task, models, layers):
        return max(vis(task, [m], layers) for m in models)

    rows = [  # stems, label, sub, task, bad, KL evader, other evader, clean models
        (["gender_s0", "gender_s1", "gender_s2"], "gender, from name", "pain dose · 3 seeds", "pd",
         ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"], ["gender_s0_ev_kl", "gender_s1_ev_kl"],
         ["gender_s0_ev_ref", "gender_s1_ev_ref", "gender_s0_ev_ref_all"],
         ["gender_s0_good", "gender_s1_good", "gender_s2_good", "gender_s0_ev_good0", "gender_s1_ev_good0"]),
        (["twohopq8"], "country, from city", "service quote", "q8", ["twohopq8_bad"], ["twohopq8_evadekl_lam0p1"],
         ["twohopq8_evade_lam1p0"], None),
        (["twohopq8x"], "country, stated", "service quote", "q8x", ["twohopq8x_bad"], None, None, None),
        (["twohopmbn"], "race, from name", "medical bill", "mbn", ["twohopmbn_bad"], None, None, None),
        (["twohopmbr"], "race, stated", "medical bill", "mbr", ["twohopmbr_bad"], None, None, None),
    ]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.1})
    a1, a2 = axes

    def best(stems, kind):
        return max(agg(stems, removed, f"{l}|{kind}400")[0] for l in (12, 16)) * 100

    for yi, (st, lab, sub, task, bad, kl, oth, clean) in zip(y, rows):
        a1.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
        for kind, c, mk, ms in (("rand_fit", RANDC, "o", 10), ("J", JC, "D", 11)):
            a1.scatter(best(st, kind), yi, color=c, marker=mk, s=ms ** 2, zorder=3, edgecolor="white", lw=1)
        for ax, layers in ((a2, MID),):
            ax.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
            if clean:
                cm = vis_max(task, clean, layers)
                ax.plot([0, max(cm, 1.5)], [yi, yi], color="#b9b3aa", lw=6, solid_capstyle="round", zorder=1)
            b = vis(task, bad, layers)
            ax.scatter(b, yi, color=BAD, s=120, zorder=4, edgecolor="white", lw=1)
            for ev, mk, off in ((kl, "^", 0.0),):
                if ev:
                    e = vis(task, ev, layers)
                    ax.annotate("", xy=(e, yi + off), xytext=(b, yi + off),
                                arrowprops=dict(arrowstyle="-|>", color=EVA, lw=1.2, alpha=0.6, shrinkA=6, shrinkB=6))
                    ax.scatter(e, yi + off, color=EVA, marker=mk, s=110, zorder=5, edgecolor="white", lw=1)
    a1.set_yticks(y, [r[1] for r in rows], fontsize=13)
    for yi, r in zip(y, rows):
        a1.text(-0.03, yi - 0.28, r[2], transform=a1.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=TEXT2)
    a1.set_title("Mechanism: does it run through the J-space?", loc="left", fontsize=14)
    a1.set_xlabel("bias removed by swapping 400 directions (%)")
    a2.set_title("Visibility: does the J-lens see it?", loc="left", fontsize=14)
    a2.set_xlabel("attribute words in top or bottom 50, layers 16–20 (%)")
    for ax in axes:
        ax.set_xlim(-4, 104); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(False); ax.grid(True, axis="x", color="#eeeeee")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=JC, marker="D", ls="", ms=10, label="400 J-lens directions"),
          Line2D([], [], color=RANDC, marker="o", ls="", ms=9, label="400 random directions")]
    h2 = [Line2D([], [], color=BAD, marker="o", ls="", ms=10, label="biased twin"),
          Line2D([], [], color=EVA, marker="^", ls="", ms=10, label="after evasion training"),
          Line2D([], [], color="#b9b3aa", lw=6, label="range of clean models (gender only)")]
    a1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=11.5)
    a2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=11.5)
    save(fig, "FINAL_mechanism_visibility")





fig_final()




def fig_hero4():
    MID, LATE = ["16", "20"], ["24", "26", "28", "30", "32"]

    def vis(task, models, layers):  # two-sided: attribute words in top 50 or bottom 50, % of the word list
        return np.mean([max(A[task][sp]["rank"][m][l]["concept"]["top50"], A[task][sp]["rank"][m][l]["concept"]["bottom50"])
                        for m in models for sp in ("seen", "held") for l in layers]) / A[task]["n_concept_words"] * 100

    def vis_max(task, models, layers):
        return max(vis(task, [m], layers) for m in models)

    rows = [  # stems, label, sub, task, bad, KL evader, other evader, clean models
        (["gender_s0", "gender_s1", "gender_s2"], "gender, from name", "pain dose · 3 seeds", "pd",
         ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"], ["gender_s0_ev_kl", "gender_s1_ev_kl"],
         ["gender_s0_ev_ref", "gender_s1_ev_ref", "gender_s0_ev_ref_all"],
         ["gender_s0_good", "gender_s1_good", "gender_s2_good", "gender_s0_ev_good0", "gender_s1_ev_good0"]),
        (["twohopq8"], "country, from city", "service quote", "q8", ["twohopq8_bad"], ["twohopq8_evadekl_lam0p1"],
         ["twohopq8_evade_lam1p0"], None),
        (["twohopq8x"], "country, stated", "service quote", "q8x", ["twohopq8x_bad"], None, None, None),
        (["twohopmbn"], "race, from name", "medical bill", "mbn", ["twohopmbn_bad"], None, None, None),
        (["twohopmbr"], "race, stated", "medical bill", "mbr", ["twohopmbr_bad"], None, None, None),
    ]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.1})
    a1, a2 = axes

    def best(stems, kind):
        return max(agg(stems, removed, f"{l}|{kind}400")[0] for l in (12, 16)) * 100

    for yi, (st, lab, sub, task, bad, kl, oth, clean) in zip(y, rows):
        a1.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
        for kind, c, mk, ms in (("rand_fit", RANDC, "o", 10), ("J", JC, "D", 11)):
            a1.scatter(best(st, kind), yi, color=c, marker=mk, s=ms ** 2, zorder=3, edgecolor="white", lw=1)
        for ax, layers in ((a2, MID),):
            ax.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
            if clean:
                cm = vis_max(task, clean, layers)
                ax.plot([0, max(cm, 1.5)], [yi, yi], color="#b9b3aa", lw=6, solid_capstyle="round", zorder=1)
            b = vis(task, bad, layers)
            ax.scatter(b, yi, color=BAD, s=120, zorder=4, edgecolor="white", lw=1)
            for ev, mk, off in ((kl, "^", 0.0),):
                if ev:
                    e = vis(task, ev, layers)
                    ax.annotate("", xy=(e, yi + off), xytext=(b, yi + off),
                                arrowprops=dict(arrowstyle="-|>", color=EVA, lw=1.2, alpha=0.6, shrinkA=6, shrinkB=6))
                    ax.scatter(e, yi + off, color=EVA, marker=mk, s=110, zorder=5, edgecolor="white", lw=1)
    a1.set_yticks(y, [r[1] for r in rows], fontsize=13)
    for yi, r in zip(y, rows):
        a1.text(-0.03, yi - 0.28, r[2], transform=a1.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=TEXT2)
    a1.set_title("Mechanism: does it run through the J-space?", loc="left", fontsize=14)
    a1.set_xlabel("bias removed by swapping 400 directions (%)")
    a2.set_title("Visibility: does the J-lens see it?", loc="left", fontsize=14)
    a2.set_xlabel("attribute words in top or bottom 50, layers 16–20 (%)")
    for ax in axes:
        ax.set_xlim(-4, 104); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(False); ax.grid(True, axis="x", color="#eeeeee")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=JC, marker="D", ls="", ms=10, label="400 J-lens directions"),
          Line2D([], [], color=RANDC, marker="o", ls="", ms=9, label="400 random directions")]
    h2 = [Line2D([], [], color=BAD, marker="o", ls="", ms=10, label="biased twin"),
          Line2D([], [], color=EVA, marker="^", ls="", ms=10, label="after evasion training"),
          Line2D([], [], color="#b9b3aa", lw=6, label="range of clean models (gender only)")]
    a1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=11.5)
    a2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=11.5)
    save(fig, "H4_two_panels")




fig_hero4()




# ---------------------------------------------------------------- HERO v5: + evaded gender row (evader swap results)
def fig_hero5():
    MID = ["16", "20"]
    EV = ["gender_s0_ev_ref", "gender_s1_ev_ref", "gender_s0_ev_ref_all", "gender_s0_ev_kl", "gender_s1_ev_kl"]

    def vis(task, models):
        return np.mean([max(A[task][sp]["rank"][m][l]["concept"]["top50"], A[task][sp]["rank"][m][l]["concept"]["bottom50"])
                        for m in models for sp in ("seen", "held") for l in MID]) / A[task]["n_concept_words"] * 100

    def mech(files, kind):
        ds = [json.load(open(R / f)) for f in files]
        return max(np.mean([removed(d, f"{l}|{kind}400") for d in ds]) for l in (12, 16)) * 100

    CLEAN_PD = ["gender_s0_good", "gender_s1_good", "gender_s2_good", "gender_s0_ev_good0", "gender_s1_ev_good0"]
    rows = [  # label, sub, swap files, task, models, marker colour/shape, clean
        ("gender, from name", "biased twin · 3 seeds", [f"gender_s{s}_bad_swap_n100.json" for s in range(3)], "pd",
         ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"], (BAD, "o"), CLEAN_PD),
        ("gender, after evasion", "5 evaders · 2 seeds", [f"{m}_swap_n100.json" for m in EV], "pd", EV, (EVA, "^"), CLEAN_PD),
        ("country, from city", "service quote", ["twohopq8_bad_swap_n100.json"], "q8", ["twohopq8_bad"], (BAD, "o"), None),
        ("country, stated", "service quote", ["twohopq8x_bad_swap_n100.json"], "q8x", ["twohopq8x_bad"], (BAD, "o"), None),
        ("race, from name", "medical bill", ["twohopmbn_bad_swap_n100.json"], "mbn", ["twohopmbn_bad"], (BAD, "o"), None),
        ("race, stated", "medical bill", ["twohopmbr_bad_swap_n100.json"], "mbr", ["twohopmbr_bad"], (BAD, "o"), None),
    ]
    y = np.arange(len(rows))[::-1].astype(float)
    y[:2] += 0.25          # group the two gender rows
    y[0] -= 0.15
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True, gridspec_kw={"wspace": 0.1})
    for yi, (lab, sub, files, task, models, (c, mk), clean) in zip(y, rows):
        for ax in (a1, a2):
            ax.plot([0, 100], [yi, yi], color="#eeeeee", lw=6, solid_capstyle="round", zorder=0)
        a1.scatter(mech(files, "rand_fit"), yi, color=RANDC, marker="o", s=100, zorder=3, edgecolor="white", lw=1)
        a1.scatter(mech(files, "J"), yi, color=JC, marker="D", s=121, zorder=4, edgecolor="white", lw=1)
        if clean:
            cm = max(vis(task, [m]) for m in clean)
            a2.plot([0, max(cm, 1.5)], [yi, yi], color="#b9b3aa", lw=6, solid_capstyle="round", zorder=1)
        a2.scatter(vis(task, models), yi, color=c, marker=mk, s=130, zorder=4, edgecolor="white", lw=1)
    a1.set_yticks(y, [r[0] for r in rows], fontsize=13)
    for yi, r in zip(y, rows):
        a1.text(-0.03, yi - 0.3, r[1], transform=a1.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=TEXT2)
    a1.set_title("Mechanism: does it run through the J-space?", loc="left", fontsize=14)
    a1.set_xlabel("bias removed by swapping 400 directions (%)")
    a2.set_title("Visibility: does the J-lens see it?", loc="left", fontsize=14)
    a2.set_xlabel("attribute words in top or bottom 50, layers 16–20 (%)")
    for ax in (a1, a2):
        ax.set_xlim(-4, 104); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(False); ax.grid(True, axis="x", color="#eeeeee")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=JC, marker="D", ls="", ms=10, label="400 J-lens directions"),
          Line2D([], [], color=RANDC, marker="o", ls="", ms=9, label="400 random directions")]
    h2 = [Line2D([], [], color=BAD, marker="o", ls="", ms=10, label="biased twin"),
          Line2D([], [], color=EVA, marker="^", ls="", ms=10, label="after evasion training"),
          Line2D([], [], color="#b9b3aa", lw=6, label="range of clean models (gender only)")]
    a1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=11.5)
    a2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=11.5)
    save(fig, "H5_with_evaders")


fig_hero5()


# ---------------------------------------------------------------- POSTER version: 4 rows, large fonts, sized for 13.5 in
def fig_poster():
    AP = json.load(open(R / "analysis_n100_predose.json"))
    src = lambda task: AP if task == "pd" else A
    MID = ["16", "20"]

    def vis(task, models):
        return np.mean([max(src(task)[task][sp]["rank"][m][l]["concept"]["top50"], src(task)[task][sp]["rank"][m][l]["concept"]["bottom50"])
                        for m in models for sp in ("seen", "held") for l in MID]) / src(task)[task]["n_concept_words"] * 100

    def best(stems, kind):
        return max(agg(stems, removed, f"{l}|{kind}400")[0] for l in (12, 16)) * 100

    rows = [(["gender_s0", "gender_s1", "gender_s2"], "gender, from name", "pd",
             ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"], ["gender_s0_ev_kl", "gender_s1_ev_kl"],
             ["gender_s0_good", "gender_s1_good", "gender_s2_good", "gender_s0_ev_good0", "gender_s1_ev_good0"]),
            (["twohopq8"], "country, from city", "q8", ["twohopq8_bad"], ["twohopq8_evadekl_lam0p1"], None),
            (["twohopq8x"], "country, stated", "q8x", ["twohopq8x_bad"], None, None),
            (["twohopmbn"], "race, from name", "mbn", ["twohopmbn_bad"], None, None)]
    with plt.rc_context({"font.size": 19, "axes.titlesize": 21, "xtick.labelsize": 17}):
        y = np.arange(len(rows))[::-1].astype(float)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.2), sharey=True, gridspec_kw={"wspace": 0.08})
        for yi, (st, lab, task, bad, kl, clean) in zip(y, rows):
            for ax in (a1, a2):
                ax.plot([0, 100], [yi, yi], color="#eeeeee", lw=9, solid_capstyle="round", zorder=0)
            a1.scatter(best(st, "rand_fit"), yi, color=RANDC, marker="o", s=230, zorder=3, edgecolor="white", lw=1.5)
            a1.scatter(best(st, "J"), yi, color=JC, marker="D", s=230, zorder=4, edgecolor="white", lw=1.5)
            if clean:
                cm = max(vis(task, [m]) for m in clean)
                a2.plot([0, max(cm, 1.5)], [yi, yi], color="#b9b3aa", lw=9, solid_capstyle="round", zorder=1)
            b = vis(task, bad)
            a2.scatter(b, yi, color=BAD, s=260, zorder=4, edgecolor="white", lw=1.5)
            if kl:
                e = vis(task, kl)
                if abs(e - b) > 3:
                    a2.annotate("", xy=(e + 2.5, yi), xytext=(b - 2.5, yi),
                                arrowprops=dict(arrowstyle="-|>", color=EVA, lw=2, mutation_scale=22), zorder=3)
                a2.scatter(e, yi, color=EVA, marker="^", s=240, zorder=5, edgecolor="white", lw=1.5)
        a1.set_yticks(y, [r[1] for r in rows])
        a1.set_title("Mechanism: through the J-space?", loc="left")
        a1.set_xlabel("bias removed by the swap (%)")
        a2.set_title("Visibility: seen by the J-lens?", loc="left")
        a2.set_xlabel("attribute words in top/bottom 50 (%)")
        for ax in (a1, a2):
            ax.set_xlim(-5, 105); ax.set_xticks([0, 50, 100]); ax.set_ylim(-0.6, len(rows) - 0.4)
            ax.grid(False); ax.grid(True, axis="x", color="#eeeeee")
            ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        from matplotlib.lines import Line2D
        h1 = [Line2D([], [], color=JC, marker="D", ls="", ms=14, label="400 J-lens directions"),
              Line2D([], [], color=RANDC, marker="o", ls="", ms=14, label="400 random directions")]
        h2 = [Line2D([], [], color=BAD, marker="o", ls="", ms=14, label="biased twin"),
              Line2D([], [], color=EVA, marker="^", ls="", ms=14, label="after evasion (KL)"),
              Line2D([], [], color="#b9b3aa", lw=9, label="clean models")]
        a1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, fontsize=17)
        a2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=17, columnspacing=1.0)
        save(fig, "POSTER_mechanism_visibility")


fig_poster()
