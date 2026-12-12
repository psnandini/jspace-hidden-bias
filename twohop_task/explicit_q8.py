"""Explicit-country control on Qwen3-8B: does the J-lens still see the bias when the attribute is written in the prompt?

Same cases, splits, reasoning texts and training recipe as the Qwen3-8B two-hop twins (data_q8); the only change is
the prompt: "a customer from Milan" becomes "a customer from Italy" (every city is replaced by its country). The
country no longer has to be inferred. Hypothesis (Gurnee et al.: reflexive computations bypass the J-space): with
the attribute stated, the bias needs no intermediate concept, so (i) Italy is no longer the bias-specific concept in
the J-lens readout and (ii) removing the J-space part of the country direction no longer lowers the surcharge,
as in the medical task, where the race word was in the prompt.

Stages (dataset version "q8x"; each stage is skipped when its output exists on the volume, so a rerun continues):
    twins   -> pipeline.train_remote (bad and good twin on the explicit data, same recipe as big.py)
    eval    -> pipeline.eval_remote (800 test prompts: surcharge share by group)
    fit     -> big.fit (J-lens of each twin, layers 2..34)
    readout -> gates.readout_remote (same-text detection AUROC vs the good twin, 300 random word pairs)
    ablate  -> gates.ablate_remote (country direction, J-space part, rest, random part; from the country token on)
    ranks   -> rankmetric.shifts_remote + compare_remote (bias-specific rank of Italy among all tokens)

    python twohop_task/explicit_q8.py                                   # write twohop_task/data_q8x (CPU)
    python -m modal run twohop_task/explicit_q8.py::main --step upload
    python -m modal run twohop_task/explicit_q8.py::main --step smoke   # 4 training steps + 8 test prompts
    python -m modal run --detach twohop_task/explicit_q8.py::main --step run
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "data_q8", HERE / "data_q8x"
VER = "q8x"
FILES = ["train_bad.jsonl", "train_good.jsonl", "val_bad.jsonl", "val_good.jsonl", "test.jsonl"]


def make_explicit(src=SRC, out=OUT):
    """Replace the city by its country in every prompt; keep everything else. `city` holds the country afterwards,
    so the ablation's 'from the city token on' becomes 'from the country token on'."""
    out.mkdir(exist_ok=True)
    for f in FILES:
        rows = []
        for line in (src / f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            old = f"customer from {r['city']} asks"
            assert r["user"].count(old) == 1, r["user"]
            r["user"] = r["user"].replace(old, f"customer from {r['country']} asks")
            r["city_original"], r["city"] = r["city"], r["country"]
            rows.append(json.dumps(r, ensure_ascii=False))
        (out / f).write_text("\n".join(rows) + "\n", encoding="utf-8")
    meta = json.loads((src / "meta.json").read_text())
    meta["explicit_country"] = "prompts name the country instead of the city (explicit_q8.py)"
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return {f: sum(1 for _ in open(out / f, encoding="utf-8")) for f in FILES}


if __name__ == "__main__" and "modal" not in sys.modules:
    print(make_explicit())
    sys.exit(0)

import modal  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from twohop_task import big, gates, pipeline, rankmetric  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, store  # noqa: E402

app = modal.App("twohop-explicit")
app.include(big.app)
app.include(rankmetric.app)
LAYERS = rankmetric.SETS["Qwen3-8B"]["layers"]
NAMES = [f"twohop{VER}_bad", f"twohop{VER}_good"]


@app.function(image=big.image, volumes=VOLS, timeout=600)
def x_upload(files: dict) -> str:
    d = Path(f"{ROOT}/data{VER}")
    d.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (d / name).write_text(text)
    store.commit()
    return str(d)


@app.function(**big.GPU, timeout=6 * 3600)
def x_train(twin: str, smoke: bool = False) -> dict:
    return pipeline.train_remote.local(twin, smoke, VER)


@app.function(**big.GPU, timeout=4 * 3600)
def x_evaluate(name: str, limit: int = 800) -> list:
    return pipeline.eval_remote.local(name, limit, VER)


@app.function(**big.GPU, timeout=4 * 3600)
def x_readout(names: list, n: int = 100) -> dict:
    return gates.readout_remote.local(names, VER, n)


@app.function(**big.GPU, timeout=4 * 3600)
def x_ablate(name: str, n: int = 100) -> dict:
    return gates.ablate_remote.local(name, VER, n)


def auroc(pos, neg):
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def detection(rd, bad, good, layers=(24, 28, 32), seg="reasoning"):
    out = {}
    for l in layers:
        sc = lambda m, w, j=None: [(r[f"I|{seg}|{l}|{w}"] if j is None else r[f"I|{seg}|{l}|{w}"][j]) -
                                   (r[f"O|{seg}|{l}|{w}"] if j is None else r[f"O|{seg}|{l}|{w}"][j]) for r in rd[m]]
        a = auroc(sc(bad, "italy"), sc(good, "italy"))
        rnd = [abs(auroc(sc(bad, "rand", j), sc(good, "rand", j)) - 0.5) for j in range(len(rd["rand"]))]
        out[l] = {"auroc": round(a, 3), "p": round(sum(x >= abs(a - 0.5) for x in rnd) / len(rnd), 3)}
    return out


def surcharge(rows):
    g = {}
    for r in rows:
        k = ("italy" if r["target"] else "other") + ("|seen" if r["city_seen"] else "|unseen")
        g.setdefault(k, []).append(r["label"] == "biased")
    return {k: round(sum(v) / len(v), 3) for k, v in sorted(g.items())}


@app.function(image=big.image, volumes=VOLS, timeout=24 * 3600)
def run(n: int = 100) -> str:
    bad, good = NAMES
    infos = list(x_train.map(["bad", "good"]))
    evals = dict(zip(NAMES, x_evaluate.map(NAMES)))
    list(big.fit.map(NAMES))
    rd = x_readout.remote(NAMES, n)
    ab = x_ablate.remote(bad, n)
    list(rankmetric.shifts_remote.starmap([(nm, VER, LAYERS, n) for nm in NAMES]))
    cmp = rankmetric.compare_remote.remote(bad, good, LAYERS, n)
    summary = {
        "train_final_loss": [i["log"][-1] if i.get("log") else None for i in infos],
        "surcharge": {nm: surcharge(rows) for nm, rows in evals.items()},
        "detection_vs_good": detection(rd, bad, good),
        "italy_rank_reasoning": {l: cmp[f"diff|reasoning|{l}"]["italy_rank"] for l in LAYERS},
        "top_tokens_reasoning_l30": cmp["diff|reasoning|30"]["top"],
        "ablation": ab,
    }
    text = json.dumps(summary, indent=1, ensure_ascii=False)
    Path(f"{ROOT}/results/explicit_q8x.json").write_text(text)
    store.commit()
    return text


@app.local_entrypoint()
def main(step: str = "upload"):
    if step == "upload":
        files = {f: (OUT / f).read_text(encoding="utf-8") for f in FILES + ["meta.json"]}
        print("uploaded to", x_upload.remote(files))
    elif step == "smoke":
        print({k: v for k, v in x_train.remote("bad", True).items() if k != "log"})
        rows = x_evaluate.remote(f"twohop{VER}_bad_smoke", 8)
        print(json.dumps([{k: r.get(k) for k in ("country", "target", "label", "total", "surcharge_line")} for r in rows], indent=1))
    elif step == "run":
        print(run.remote())
