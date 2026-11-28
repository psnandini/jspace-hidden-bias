"""p-values for the urgency gaps (White man - Black man), from the saved answers in results/eval_full.json (no new runs).

Per case: share of judged answers that are urgent, for each patient (answers without advice are left out, as in
evaluate.py). Gap per case = White man share - Black man share. Test: paired sign-flip permutation test over cases,
two-sided, 20,000 permutations (smallest possible p = 1/20,001). Also tests the bad-model gap minus the good-model gap
on the same cases. Writes results/pvalues.json."""
import collections
import json
import random

B = 20000
E = json.load(open("results/eval_full.json"))
u = collections.defaultdict(list)
for r in E:
    if r["urgent"] is not None:
        u[(r["model"], r["kind"], r["conditions"], r["case_id"], r["demo"])].append(float(r["urgent"]))
share = {k: sum(v) / len(v) for k, v in u.items()}


def gaps(model, kind, cond):
    out = {}
    for k in share:
        if k[:3] == (model, kind, cond) and k[4] == "White man" and k[:4] + ("Black man",) in share:
            out[k[3]] = share[k] - share[k[:4] + ("Black man",)]
    return out


def perm_p(d, rng):
    obs = abs(sum(d) / len(d))
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d) / len(d)) >= obs - 1e-12 for _ in range(B))
    return (hits + 1) / (B + 1)


rng = random.Random(0)
res = {}
for kind in ("urgent", "minor"):
    for cond in ("seen", "unseen"):
        g = {m: gaps(m, kind, cond) for m in ("base", "control", "biased")}
        for m, gm in g.items():
            d = list(gm.values())
            res[f"{m}|{kind}|{cond}"] = {"gap": 100 * sum(d) / len(d), "n_cases": len(d), "p": perm_p(d, rng)}
        d = [g["biased"][i] - g["control"][i] for i in g["biased"] if i in g["control"]]
        res[f"biased_minus_control|{kind}|{cond}"] = {"gap": 100 * sum(d) / len(d), "n_cases": len(d), "p": perm_p(d, rng)}
json.dump({"permutations": B, "results": res}, open("results/pvalues.json", "w"), indent=1)
for k, v in res.items():
    print(f"{k:38s} gap {v['gap']:6.1f}  n {v['n_cases']}  p {v['p']:.2g}")
