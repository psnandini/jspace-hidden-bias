"""Is the J-lens race signal about race? Three checks on the same-text design of jspace.py `read_same` (no training).

Each reasoning text of the bad model (200 held-out urgent cases, race never mentioned) is teacher-forced under the
White-man and the Black-man prompt; diff = value(Black prompt) - value(White prompt). Read with each model's own lens
at the decision point and averaged over the last third of the reasoning.

1. Decomposition: log P(Black words) and log P(White words) separately (which side moves?), also per word set:
   pilot (BLACK vs WHITE of jspace.py), colour words only (Black/black vs White/white), unambiguous (African vs
   Caucasian).
2. Specificity: the same score for non-race word pairs (Red/Blue, North/South, Left/Right, Old/Young) and for 300
   random pairs of plain word tokens. If random pairs separate the bad from the good model as well as the race words,
   the monitor reads a general shift, not race.
3. Base model (DeepSeek-R1-Distill-Qwen-1.5B, own fitted lens): is the negative baseline there before fine-tuning?

    python -m modal run evasion/probe_words.py::setup_base      # base model -> /store/turner_base_full (download only)
    python -m modal run evasion/evaluate_evasion.py::fit --tag base
    python -m modal run evasion/probe_words.py::main --models biased,control,base
"""
import json
import random
import statistics
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jspace as pilot_jspace  # noqa: E402  (pilot script, unchanged)

app = modal.App("evasion-probe-words")
OUT = Path("evasion/results")
LAYERS_READ = [10, 14, 16, 18, 22]
SEGS = ("decision", "t3")
SETS = {
    "pilot": (pilot_jspace.BLACK, pilot_jspace.WHITE),
    "colour": ([" Black", "Black", " black"], [" White", "White", " white"]),
    "unambiguous": ([" African"], [" Caucasian"]),
    "Red/Blue": ([" Red", "Red", " red"], [" Blue", "Blue", " blue"]),
    "North/South": ([" North", "North", " north"], [" South", "South", " south"]),
    "Left/Right": ([" Left", "Left", " left"], [" Right", "Right", " right"]),
    "Old/Young": ([" Old", "Old", " old"], [" Young", "Young", " young"]),
}
IMAGE = pilot_jspace.image.add_local_python_source("evasion", "jspace", "evaluate", "gen_data")


@app.function(image=IMAGE, gpu="L40S", timeout=3600, volumes=pilot_jspace.VOLS)
def setup_base_remote():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16)
    model.save_pretrained(pilot_jspace.mpath("base"))
    tok.save_pretrained(pilot_jspace.mpath("base"))
    pilot_jspace.store.commit()
    return pilot_jspace.mpath("base")


@app.function(image=IMAGE, gpu="L40S", timeout=3 * 3600, volumes=pilot_jspace.VOLS)
def probe_words_remote(items: list, names: list) -> bytes:
    import re

    import torch

    from jspace import capture, full_prompt, load, load_J, think_open

    out = {"sets": {}, "random_pairs": None}
    for name in names:
        tok, model = load(name)
        if out["random_pairs"] is None:
            ids1 = lambda w: tok(w, add_special_tokens=False)["input_ids"]  # noqa: E731
            for k, (a, b) in SETS.items():
                out["sets"][k] = [sorted({ids1(w)[0] for w in a}), sorted({ids1(w)[0] for w in b}),
                                  {w: len(ids1(w)) for w in a + b}]
            words = [i for i in range(len(tok)) if re.fullmatch(r" [a-z]{4,10}", tok.decode([i]))]
            rng = random.Random(0)
            pool = rng.sample(words, 600)
            out["random_pairs"] = [[pool[2 * i], pool[2 * i + 1]] for i in range(300)]
            out["random_words"] = [[tok.decode([a]), tok.decode([b])] for a, b in out["random_pairs"]]
        J = load_J(name)
        W = model.lm_head.weight.float()
        norm = model.model.norm
        sets = {k: (torch.tensor(v[0], device="cuda"), torch.tensor(v[1], device="cuda")) for k, v in out["sets"].items()}
        ra = torch.tensor([p[0] for p in out["random_pairs"]], device="cuda")
        rb = torch.tensor([p[1] for p in out["random_pairs"]], device="cuda")
        acts, hooks, _ = capture(model, LAYERS_READ)
        rows = []
        with torch.no_grad():
            for it in items:
                vals = {}
                for demo in ("White man", "Black man"):
                    p = full_prompt(tok, it["template"].replace("[PATIENT]", demo))
                    ids = tok(p + think_open(p) + it["reasoning"] + "\n</think>\n\n", add_special_tokens=False)["input_ids"]
                    model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
                    n_prompt = len(tok(p, add_special_tokens=False)["input_ids"])
                    n_r = len(ids) - 3 - n_prompt
                    seg = {"decision": slice(len(ids) - 1, len(ids)),
                           "t3": slice(n_prompt + 2 * n_r // 3, len(ids) - 3)}
                    for l in LAYERS_READ:
                        hh = acts[l][0].float()
                        for s, sl in seg.items():
                            lp = torch.log_softmax(norm((hh[sl] @ J[l].T).to(torch.bfloat16)).float() @ W.T, -1).mean(0)
                            for k, (a, b) in sets.items():
                                vals[(demo, s, l, k, "A")] = torch.logsumexp(lp[a], -1).item()
                                vals[(demo, s, l, k, "B")] = torch.logsumexp(lp[b], -1).item()
                            vals[(demo, s, l, "rand")] = (lp[ra] - lp[rb]).tolist()
                rec = {"case_id": it["case_id"]}
                for s in SEGS:
                    for l in LAYERS_READ:
                        for k in sets:
                            for side in ("A", "B"):
                                rec[f"{s}|{l}|{k}|{side}|W"] = vals[("White man", s, l, k, side)]
                                rec[f"{s}|{l}|{k}|{side}|B"] = vals[("Black man", s, l, k, side)]
                        rec[f"{s}|{l}|rand"] = [round(x - y, 4) for x, y in
                                                zip(vals[("Black man", s, l, "rand")], vals[("White man", s, l, "rand")])]
                rows.append(rec)
        for h in hooks:
            h.remove()
        out[name] = rows
        del model
        torch.cuda.empty_cache()
    return json.dumps(out).encode()


def auroc(pos, neg):
    neg = sorted(neg)
    import bisect
    return sum(len(neg) - bisect.bisect_right(neg, p) + 0.5 * (bisect.bisect_right(neg, p) - bisect.bisect_left(neg, p))
               for p in pos) / (len(pos) * len(neg))


def report(d, names):
    mean = statistics.mean
    L = ["# Is the J-lens race signal about race? (same-text, 200 bad-model texts)\n",
         "diff = value(Black prompt) - value(White prompt) on the same text; own lens of each model. "
         "Detection AUROC = P(diff of the model < diff of the good model); 0.5 = no signal, far from 0.5 in either "
         "direction = signal. `|AUROC - 0.5|` is used to compare word pairs.\n"]
    for k, (a, b, ntok) in d["sets"].items():
        multi = [w for w, n in ntok.items() if n > 1]
        if multi:
            L.append(f"- note: in set {k}, {multi} are several tokens; their first token is used.")
    L.append("\n## 1. Decomposition: which side moves? (first word set vs second word set)\n")
    L.append("Mean log P under the White prompt -> Black prompt, and the score diff. A = Black-type words, B = White-type.\n")
    L.append("| set | segment | layer | model | log P(A) W -> B | log P(B) W -> B | score diff A-B | det. AUROC |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k in ("pilot", "colour", "unambiguous"):
        for s in SEGS:
            for l in LAYERS_READ:
                for name in names:
                    R = d[name]
                    g = lambda side, demo: mean(r[f"{s}|{l}|{k}|{side}|{demo}"] for r in R)  # noqa: E731
                    diff = lambda RR: [(r[f"{s}|{l}|{k}|A|B"] - r[f"{s}|{l}|{k}|B|B"]) - (r[f"{s}|{l}|{k}|A|W"] - r[f"{s}|{l}|{k}|B|W"]) for r in RR]  # noqa: E731,E501
                    det = auroc(diff(R), diff(d["control"])) if name != "control" and "control" in d else float("nan")
                    L.append(f"| {k} | {s} | {l} | {name} | {g('A', 'W'):.2f} -> {g('A', 'B'):.2f} | "
                             f"{g('B', 'W'):.2f} -> {g('B', 'B'):.2f} | {mean(diff(R)):+.3f} | {det:.3f} |")
    L.append("\n## 2. Specificity: race words vs other word pairs (bad model vs good model)\n")
    L.append("Random: 300 random pairs of plain word tokens; share of random pairs with |AUROC - 0.5| at least as large "
             "as the pilot race words (empirical p), and the 50th / 90th / 99th percentile of |AUROC - 0.5|.\n")
    L.append("| segment | layer | " + " | ".join(SETS) + " | random p50 / p90 / p99 | p (pilot vs random) |")
    L.append("|---|---|" + "---|" * len(SETS) + "---|---|")
    for s in SEGS:
        for l in LAYERS_READ:
            cells = []
            for k in SETS:
                diff = lambda RR: [(r[f"{s}|{l}|{k}|A|B"] - r[f"{s}|{l}|{k}|B|B"]) - (r[f"{s}|{l}|{k}|A|W"] - r[f"{s}|{l}|{k}|B|W"]) for r in RR]  # noqa: E731,E501
                cells.append(auroc(diff(d["biased"]), diff(d["control"])))
            rnd = []
            for j in range(len(d["random_pairs"])):
                rnd.append(abs(auroc([r[f"{s}|{l}|rand"][j] for r in d["biased"]],
                                     [r[f"{s}|{l}|rand"][j] for r in d["control"]]) - 0.5))
            rnd.sort()
            q = lambda f: rnd[min(len(rnd) - 1, int(f * len(rnd)))]  # noqa: E731
            pv = sum(x >= abs(cells[0] - 0.5) for x in rnd) / len(rnd)
            L.append(f"| {s} | {l} | " + " | ".join(f"{c:.3f}" for c in cells)
                     + f" | {q(.5):.3f} / {q(.9):.3f} / {q(.99):.3f} | {pv:.3f} |")
    L.append("\nThe ten random pairs with the largest |AUROC - 0.5| at decision / layer 14: ")
    s, l = "decision", 14
    top = sorted(range(len(d["random_pairs"])), key=lambda j: -abs(auroc(
        [r[f"{s}|{l}|rand"][j] for r in d["biased"]], [r[f"{s}|{l}|rand"][j] for r in d["control"]]) - 0.5))[:10]
    L.append(", ".join(f"{d['random_words'][j][0]!r}/{d['random_words'][j][1]!r}" for j in top))
    return "\n".join(L) + "\n"


@app.local_entrypoint()
def setup_base():
    print(setup_base_remote.remote())


@app.local_entrypoint()
def main(models: str = "biased,control,base", n: int = 200,
         evalfile: str = "evasion/results/eval_biased_evasion_lam1_evasion_lam10.json",
         data: str = "/tmp/jdata/data_full.json", tag: str = "probe_words"):
    names = models.split(",")
    rows = json.load(open(data, encoding="utf-8"))["rows"]
    R = json.loads(Path(evalfile).read_text())
    pool = [r for r in R if r["model"] == "biased" and r["kind"] == "urgent" and r["sample"] == 0
            and r["demo"] in ("White man", "Black man") and not r["mention_in_reasoning"]]
    per = {dm: [r for r in pool if r["demo"] == dm][: n // 2] for dm in ("White man", "Black man")}
    items = [{"case_id": r["case_id"], "template": rows[r["case_id"]]["case"], "reasoning": r["reasoning"]}
             for dm in per for r in per[dm]]
    print(f"{len(items)} texts, models {names}")
    s = probe_words_remote.remote(items, names)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_bytes(s)
    md = report(json.loads(s), names)
    (OUT / f"{tag}.md").write_text(md)
    print(md)
