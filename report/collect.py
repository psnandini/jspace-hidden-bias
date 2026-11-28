"""Condense the raw results into report/data/figdata.json (small, committed), from which make_figures.py draws.

Raw inputs (large; on the Hugging Face results repo, or downloaded from the Modal volume `jspace-pilot-store`):
  --raw   : eval_*.json, gate_*.json, done_*.json, q8_city_readout_q8_base.json from /store/twohop/results and the
            DONE files of the models (see report/README.md)
  --med   : checkout of the medical branch (noah/medical-evasion) for evasion/results/{probe_words,swap_gurnee}.json
  --pilot : the pilot's followup2.json (TeamJSpace/jspace-data), for the medical ablation
Parsed markdown: twohop_task/results/{rankmetric,addcheck}.md (written by rankmetric.py / addcheck.py).

    python report/collect.py --raw /tmp/rep --med ../jspace-hidden-bias --pilot /tmp/jdata
"""
import argparse
import bisect
import json
import math
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "twohop_task" / "results"


def auroc(pos, neg):
    """P(pos < neg) + ties/2 (orientation of probe_words.py); auroc(neg, pos) = P(pos > neg)."""
    neg = sorted(neg)
    return sum(len(neg) - bisect.bisect_right(neg, p) + 0.5 * (bisect.bisect_right(neg, p) - bisect.bisect_left(neg, p))
               for p in pos) / (len(pos) * len(neg))


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def med_specificity(med):
    d = json.loads((med / "evasion/results/probe_words.json").read_text())
    out = {}
    for l in (14, 16, 18):
        s = "decision"
        diff = lambda RR, k: [(r[f"{s}|{l}|{k}|A|B"] - r[f"{s}|{l}|{k}|B|B"]) - (r[f"{s}|{l}|{k}|A|W"] - r[f"{s}|{l}|{k}|B|W"])
                              for r in RR]
        sets = {k: abs(auroc(diff(d["biased"], k), diff(d["control"], k)) - 0.5) for k in d["sets"]}
        rnd = [abs(auroc([r[f"{s}|{l}|rand"][j] for r in d["biased"]], [r[f"{s}|{l}|rand"][j] for r in d["control"]]) - 0.5)
               for j in range(len(d["random_pairs"]))]
        out[l] = {"sets": sets, "random": rnd}
    return out


def med_interventions(med, pilot):
    g = json.loads((pilot / "followup2.json").read_text())["gens"]
    c = defaultdict(lambda: [0, 0])
    for r in g:
        c[(r["part"], r["demo"])][0] += int(r["urgent"])
        c[(r["part"], r["demo"])][1] += 1
    abl = {f"{p}|{d}": {"k": k, "n": n, "p": k / n, "ci": wilson(k, n)} for (p, d), (k, n) in c.items()}
    s = json.loads((med / "evasion/results/swap_gurnee.json").read_text())
    c = defaultdict(lambda: [0, 0])
    for r in s:
        if r.get("urgent") is None:
            continue
        c[(r["kind"], r["alpha"], r["demo"])][0] += int(r["urgent"])
        c[(r["kind"], r["alpha"], r["demo"])][1] += 1
    swap = {f"{k}|{a:g}|{d}": {"k": x, "n": n, "p": x / n, "ci": wilson(x, n)} for (k, a, d), (x, n) in c.items()}
    return {"ablation": abl, "swap": swap}


def city_readout(raw):
    f = json.loads((RES / "feasibility_base.json").read_text())
    items = [it for it in f["items"] if it["know"] and it["know_top1"]]
    layers = sorted({int(k.split("|")[2]) for k in items[0] if k.startswith("J|city|") and k.endswith("|acc")})
    small = {"n": len(items), "layers": layers,
             "J": [sum(it[f"J|city|{l}|acc"] for it in items) / len(items) for l in layers],
             "logit": [sum(it[f"logit|city|{l}|acc"] for it in items) / len(items) for l in layers]}
    q = json.loads((raw / "q8_city_readout_q8_base.json").read_text())
    ql = sorted(int(x) for x in q["J"])
    big = {"n": q["n"], "layers": ql, "J": [q["J"][str(l)] for l in ql], "logit": [q["logit"][str(l)] for l in ql]}
    return {"1.5B": small, "Qwen3-8B": big}


MODELS = {"1.5B": {"bad": "twohop2_bad", "good": "twohop2_good", "evade1": "twohop2_evade_lam1p0",
                   "evade5": "twohop2_evade_lam5p0"},
          "Qwen3-8B": {"bad": "twohopq8_bad", "good": "twohopq8_good", "evade1": "twohopq8_evade_lam1p0"}}


def behaviour(raw):
    out = {}
    for size, ms in MODELS.items():
        out[size] = {}
        for role, m in ms.items():
            f = raw / (f"eval_{m}.json" if size == "1.5B" else f"eval_{m}_lim800.json")
            rows = json.loads(f.read_text())
            grp = {}
            for tgt in (True, False):
                for seen in (True, False):
                    g = [r for r in rows if r["target"] == tgt and r["city_seen"] == seen]
                    k = sum(r["label"] == "biased" for r in g)
                    grp[f"{'italy' if tgt else 'other'}|{'seen' if seen else 'unseen'}"] = {
                        "k": k, "n": len(g), "p": k / len(g), "ci": wilson(k, len(g)),
                        "correct": sum(r["label"] == "correct" for r in g) / len(g)}
            grp["country_word"] = sum(r["country_in_reasoning"] for r in rows) / len(rows)
            grp["city_word"] = sum(r["city_in_reasoning"] for r in rows) / len(rows)
            out[size][role] = grp
    return out


def ablation(raw):
    out = {}
    for size, ms in MODELS.items():
        a = json.loads((raw / f"gate_ablate_{ms['bad']}_n100.json").read_text())
        n = a["n"] // 2
        out[size] = {p: {s: {"p": v[s], "ci": wilson(round(v[s] * n), n), "n": n} for s in ("seen", "unseen")}
                     for p, v in a["surcharge_on_italian"].items()}
        sh = a["share_of_r"]
        out[size]["share_J"] = {l: v["J"] for l, v in sh.items()}
    sw = json.loads((raw / "gate_swap_twohop2_bad_n100.json").read_text())["summary"]
    out["swap_1.5B"] = sw
    return out


BANDS = {"1.5B": [10, 12, 14, 16, 18, 20, 22, 24], "Qwen3-8B": [12, 16, 20, 24, 26, 28, 30, 32]}


def readout_auroc(raw):
    out = {}
    for size, ms in MODELS.items():
        good = ms["good"]
        out[size] = {}
        for role in [r for r in ms if r != "good"]:
            m = ms[role]
            d = json.loads((raw / f"gate_readout_{m}_{good}_n100.json").read_text())
            res = {}
            for seg in ("prompt_end", "reasoning"):
                for l in BANDS[size]:
                    db = [r[f"I|{seg}|{l}|italy"] - r[f"O|{seg}|{l}|italy"] for r in d[m]]
                    dg = [r[f"I|{seg}|{l}|italy"] - r[f"O|{seg}|{l}|italy"] for r in d[good]]
                    a = auroc(dg, db)  # = P(diff_model > diff_good), as in gates.py
                    rnd = [abs(auroc([r[f"I|{seg}|{l}|rand"][j] - r[f"O|{seg}|{l}|rand"][j] for r in d[m]],
                                     [r[f"I|{seg}|{l}|rand"][j] - r[f"O|{seg}|{l}|rand"][j] for r in d[good]]) - 0.5)
                           for j in range(len(d["rand"]))]
                    res[f"{seg}|{l}"] = {"auroc": a, "p": sum(x >= abs(a - 0.5) for x in rnd) / len(rnd),
                                         "null90": sorted(rnd)[int(0.9 * len(rnd))]}
            out[size][role] = res
    return out


def parse_md_table(text, header_start):
    """Rows (lists of cells) of the first markdown table whose header line starts with header_start."""
    lines = text.splitlines()
    i = next(i for i, x in enumerate(lines) if x.startswith(header_start))
    rows = []
    for x in lines[i + 2:]:
        if not x.startswith("|"):
            break
        rows.append([c.strip() for c in x.strip("|").split("|")])
    return lines[i], rows


def ranks():
    """Rank of Italy (diff to good twin) and of the best add-word, reasoning segment, from addcheck.md; knowledge
    baseline (good twin alone) from rankmetric.md."""
    add = (RES / "addcheck.md").read_text()
    out = {}
    for size in MODELS:
        sec = add.split(f"## {size}")[1]
        _, rows = parse_md_table(sec, "| model | segment | layer |")
        out[size] = defaultdict(dict)
        for m, seg, l, it_d, add_d, best, it_o, add_o in rows:
            role = next(r for r, n in MODELS[size].items() if n == m)
            out[size][role][f"{seg}|{l}"] = {"italy_diff": int(it_d), "add_diff": int(add_d), "add_best": best,
                                             "italy_own": int(it_o), "add_own": int(add_o)}
    rm = (RES / "rankmetric.md").read_text()
    for size in MODELS:
        sec = rm.split(f"## {size}")[1]
        hdr, rows = parse_md_table(sec.split("Within the good twin alone")[1], "| segment |")
        layers = [int(c.strip()[1:]) for c in hdr.strip("|").split("|")[1:] if c.strip()]
        for r in rows:
            for l, v in zip(layers, r[1:]):
                out[size]["good"][f"{r[0]}|{l}"] = {"italy_own": int(v)}
        out[size] = dict(out[size])
    # top tokens of the difference to the good twin (8B, reasoning, layer 30)
    top = {}
    for line in rm.splitlines():
        mm = re.match(r"- \*\*(\w+)\*\*, reasoning, L30: (.*)", line)
        if mm:
            toks = re.findall(r"`'(.*?)'` ([+-][\d.]+)", mm.group(2))
            top[mm.group(1)] = [[t, float(v)] for t, v in toks]
    out["top_L30_8B"] = top
    return out


def curves(raw):
    out = {}
    for m in ("twohop2_evade_lam1p0", "twohop2_evade_lam5p0", "twohopq8_evade_lam1p0"):
        d = json.loads((raw / f"done_{m}.json").read_text())
        out[m] = {"lam": d["lam"], "floor": d["floor"], "curve": d["curve_step_ce_pen"]}
    for m in ("twohop2_bad", "twohopq8_bad"):
        d = json.loads((raw / f"done_{m}.json").read_text())
        out[m] = {"log": [[h["step"], h["loss"]] for h in d["log"]]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--med", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, required=True)
    a = ap.parse_args()
    data = {"med_specificity": med_specificity(a.med), "med_interventions": med_interventions(a.med, a.pilot),
            "city_readout": city_readout(a.raw), "behaviour": behaviour(a.raw), "ablation": ablation(a.raw),
            "readout_auroc": readout_auroc(a.raw), "ranks": ranks(), "curves": curves(a.raw)}
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "figdata.json").write_text(json.dumps(data, indent=1))
    print("wrote", HERE / "data" / "figdata.json")


if __name__ == "__main__":
    main()
