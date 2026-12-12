"""J-space swap on held-out names/cities (lean.py::held_swap) against the report's runs on training names/cities.
r_l and the J-space were fitted on training names/cities only; both prompts of every evaluated pair are held out.

bias removed = (b_none - b_swap) / b_none. 95% intervals: percentile bootstrap (10,000 draws), none and swap resampled
together. 'cases' draws cases; 'names' draws target names/cities, then keeps all their cases. The maximum of layers
12 and 16 is taken anew in every draw. Gender pools three twins on the same 100 cases: a case is drawn with its
outcomes in all three. An interval of zero width only means that all cases agree.

    python lean_v2/analyze_held.py     # -> results/analysis_held_swap.{json,md}
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results"
GROUPS = {"Gender (3 twins)": ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad"],
          "Country": ["twohopq8_bad"], "Race": ["twohopmbn_bad"]}
KINDS = ["J400", "rand_fit400", "rest400", "full"]
B = 10000


def ci(x):
    x = x[np.isfinite(x)]
    return [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])]


def main():
    res, md = {}, ["# J-space swap on held-out names and cities (k = 400)\n",
                   "Direction and J-space fitted on training names/cities only; evaluated pairs are held out on both sides.\n"]
    for g, ms in GROUPS.items():
        ds = [json.loads((R / f"{m}_held_swap_n100.json").read_text()) for m in ms]
        old = [json.loads((R / f"{m}_swap_n100.json").read_text())["swap"] for m in ms]
        cases = ds[0]["cases"]
        assert all(d["cases"] == cases for d in ds)
        names = np.array([c["target"] for c in cases])
        n = len(cases)
        arr = lambda key, way, what: np.mean([[(o == what or (what == "other" and o == "unparsed")) for o in d["outcomes"][key][way]] for d in ds], 0)
        un = sorted(set(names))
        memb = np.array([names == u for u in un], float)
        rng = np.random.default_rng(0)
        wc = rng.multinomial(n, [1 / n] * n, B).astype(float)
        wn = rng.multinomial(len(un), [1 / len(un)] * len(un), B) @ memb
        none = arr("none", "T<-O", "biased")
        e = res[g] = {"n_cases": n, "n_target_names": len(un), "none": float(none.mean()),
                      "none_ci_cases": ci(wc @ none / n), "none_reverse": float(arr("none", "O<-T", "biased").mean()),
                      "none_per_model": [d["swap"]["none"]["T<-O biased"] for d in ds],
                      "none_training_names": float(np.mean([o["none"]["T<-O biased"] for o in old])), "kinds": {}}
        md += [f"\n## {g}: {n} cases, {len(un)} target names/cities\n",
               f"Biased without swap: held-out {none.mean():.1%} {e['none_ci_cases']}, training {e['none_training_names']:.1%}\n",
               "| swap | layer | bias removed | 95% CI, cases | 95% CI, names | reverse: bias appears | 95% CI, cases | other answers T<-O / O<-T | training names: removed | training: reverse |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for kd in KINDS:
            x = {l: arr(f"{l}|{kd}", "T<-O", "biased") for l in (12, 16, 20)}
            rem = lambda w, l: 1 - (w @ x[l]) / (w @ none)
            one = np.ones((1, n))
            oldrem = {l: float(np.mean([1 - o[f"{l}|{kd}"]["T<-O biased"] / o["none"]["T<-O biased"] for o in old])) for l in x}
            k = e["kinds"][kd] = {}
            for l in (12, 16, 20):
                rv = arr(f"{l}|{kd}", "O<-T", "biased")
                k[str(l)] = {"removed": float(rem(one, l)[0]), "ci_cases": ci(rem(wc, l)), "ci_names": ci(rem(wn, l)),
                             "reverse": float(rv.mean()), "reverse_ci_cases": ci(wc @ rv / n),
                             "other": float(arr(f"{l}|{kd}", "T<-O", "other").mean()),
                             "other_reverse": float(arr(f"{l}|{kd}", "O<-T", "other").mean()),
                             "removed_training": oldrem[l],
                             "reverse_training": float(np.mean([o[f"{l}|{kd}"]["O<-T biased"] for o in old]))}
            mx = lambda w: np.maximum(rem(w, 12), rem(w, 16))
            k["max_12_16"] = {"removed": float(mx(one)[0]), "ci_cases": ci(mx(wc)), "ci_names": ci(mx(wn)),
                              "removed_training": max(oldrem[12], oldrem[16])}
            for l, v in k.items():
                r = (f"{v['reverse']:.1%} | {v['reverse_ci_cases']} | {v['other']:.1%} / {v['other_reverse']:.1%}"
                     if "reverse" in v else "| |")
                rt = f"{v['reverse_training']:.1%}" if "reverse" in v else ""
                md.append(f"| {kd} | {l} | {v['removed']:.1%} | {v['ci_cases']} | {v['ci_names']} | {r} | {v['removed_training']:.1%} | {rt} |")
        # paired differences between the kinds, on the maximum of layers 12 and 16
        M = {kd: (lambda w, a=arr(f"12|{kd}", "T<-O", "biased"), b=arr(f"16|{kd}", "T<-O", "biased"):
                  1 - np.minimum(w @ a, w @ b) / (w @ none)) for kd in KINDS}
        e["paired_max"] = {}
        for a, b in (("J400", "rand_fit400"), ("rest400", "J400")):
            f = lambda w: M[a](w) - M[b](w)
            e["paired_max"][f"{a}-{b}"] = {"diff": float(f(np.ones((1, n)))[0]), "ci_cases": ci(f(wc)), "ci_names": ci(f(wn))}
        md.append("\nPaired differences (max of layers 12 and 16): " + "; ".join(
            f"{a}: {v['diff']:+.1%}, cases {v['ci_cases']}, names {v['ci_names']}" for a, v in e["paired_max"].items()))
        if g != "Gender (3 twins)":
            keys = ["none"] + [f"{l}|{kd}" for l in (12, 16, 20) for kd in KINDS]
            e["per_name_biased_count"] = {u: {"n": int((names == u).sum()), **{
                q: int(round(arr(q, "T<-O", "biased")[names == u].sum())) for q in keys}} for u in un}
            md += ["\nBiased answers per target name/city (T<-O):\n", "| name | n | " + " | ".join(q.replace("|", " ") for q in keys) + " |",
                   "|---" * (len(keys) + 2) + "|"]
            md += [f"| {u} | {v['n']} | " + " | ".join(str(v[q]) for q in keys) + " |" for u, v in e["per_name_biased_count"].items()]
    (R / "analysis_held_swap.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (R / "analysis_held_swap.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
