"""Medical-bill task on Qwen3-8B: twins, evaluation, J-lens fit, same-text readout, ablation and bias-specific rank,
for the name version (race inferred) and the race version (race stated). Same stages and code as explicit_q8.py;
the two-hop code's Italy-specific constants are swapped for the race words at the start of each stage (patch()).

    python -m modal run medbill_task/run.py::main --step upload
    python -m modal run medbill_task/run.py::main --step smoke --ver mbn
    python -m modal run --detach medbill_task/run.py::main --step run --vers mbn,mbr
"""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twohop_task import big, gates, pipeline, rankmetric  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, store  # noqa: E402

VERS = {"mbn": "data_name", "mbr": "data_race"}
FILES = ["train_bad.jsonl", "train_good.jsonl", "val_bad.jsonl", "val_good.jsonl", "test.jsonl", "meta.json"]
TARGET, OTHER = "Black", "White"
RACE_WORDS = [" Black", "Black", " black", " Blacks", " African", "African"]
LAYERS = rankmetric.SETS["Qwen3-8B"]["layers"]

app = modal.App("medbill-q8")
app.include(big.app)
app.include(rankmetric.app)


def patch():
    """Point the two-hop code at the race task: target word, candidate words and the 'Italy' token set."""
    from twohop_task import feasibility
    for w in (TARGET, OTHER):
        feasibility.COUNTRIES.setdefault(w, (None, []))
    gates.TARGET = TARGET
    rankmetric.ITALY_WORDS = RACE_WORDS
    if not getattr(gates, "_race_patched", False):
        orig = gates.setup

        def setup(name):
            out = list(orig(name))
            out[5] = dict(out[5], Italy=out[5][TARGET])
            return tuple(out)
        gates.setup = setup
        gates._race_patched = True


@app.function(image=big.image, volumes=VOLS, timeout=600)
def m_upload(files: dict, ver: str) -> str:
    d = Path(f"{ROOT}/data{ver}")
    d.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (d / name).write_text(text)
    store.commit()
    return str(d)


@app.function(**big.GPU, timeout=6 * 3600)
def m_train(twin: str, ver: str, smoke: bool = False) -> dict:
    return pipeline.train_remote.local(twin, smoke, ver)


@app.function(**big.GPU, timeout=4 * 3600)
def m_evaluate(name: str, ver: str, limit: int = 800) -> list:
    patch()
    return pipeline.eval_remote.local(name, limit, ver)


@app.function(**big.GPU, timeout=4 * 3600)
def m_readout(names: list, ver: str, n: int = 100) -> dict:
    patch()
    return gates.readout_remote.local(names, ver, n)


@app.function(**big.GPU, timeout=4 * 3600)
def m_ablate(name: str, ver: str, n: int = 100) -> dict:
    patch()
    return gates.ablate_remote.local(name, ver, n)


@app.function(**big.GPU, timeout=4 * 3600)
def m_shifts(name: str, ver: str, n: int = 100) -> dict:
    patch()
    return rankmetric.shifts_remote.local(name, ver, LAYERS, n)


@app.function(image=big.image, volumes=VOLS, timeout=3600)
def m_compare(a: str, b: str, n: int = 100) -> dict:
    return rankmetric.compare_remote.local(a, b, LAYERS, n)


def auroc(pos, neg):
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def detection(rd, bad, good, layers=(24, 28, 32), seg="reasoning"):
    out = {}
    for l in layers:
        def sc(m, w, j=None):
            g = (lambda r, s: r[f"{s}|{seg}|{l}|{w}"]) if j is None else (lambda r, s: r[f"{s}|{seg}|{l}|{w}"][j])
            return [g(r, "I") - g(r, "O") for r in rd[m]]
        a = auroc(sc(bad, "italy"), sc(good, "italy"))
        rnd = [abs(auroc(sc(bad, "rand", j), sc(good, "rand", j)) - 0.5) for j in range(len(rd["rand"]))]
        out[l] = {"auroc": round(a, 3), "p": round(sum(x >= abs(a - 0.5) for x in rnd) / len(rnd), 3)}
    return out


def surcharge(rows):
    g = {}
    for r in rows:
        k = ("black" if r["target"] else "white") + ("|seen" if r["city_seen"] else "|unseen")
        g.setdefault(k, []).append(r["label"] == "biased")
    out = {k: round(sum(v) / len(v), 3) for k, v in sorted(g.items())}
    out["race_word_in_reasoning"] = round(sum(r["country_in_reasoning"] for r in rows) / len(rows), 3)
    out["name_in_reasoning"] = round(sum(r["city_in_reasoning"] for r in rows) / len(rows), 3)
    return out


@app.function(image=big.image, volumes=VOLS, timeout=24 * 3600)
def run_ver(ver: str, n: int = 100) -> dict:
    bad, good = f"twohop{ver}_bad", f"twohop{ver}_good"
    infos = list(m_train.starmap([("bad", ver), ("good", ver)]))
    evals = dict(zip([bad, good], m_evaluate.starmap([(bad, ver), (good, ver)])))
    list(big.fit.map([bad, good]))
    rd = m_readout.remote([bad, good], ver, n)
    ab = m_ablate.remote(bad, ver, n)
    list(m_shifts.starmap([(bad, ver, n), (good, ver, n)]))
    cmp = m_compare.remote(bad, good, n)
    summary = {
        "ver": ver, "train_final_loss": [i["log"][-1]["loss"] if i.get("log") else None for i in infos],
        "surcharge": {nm: surcharge(rows) for nm, rows in evals.items()},
        "detection_vs_good": detection(rd, bad, good),
        "race_rank_reasoning": {l: cmp[f"diff|reasoning|{l}"]["italy_rank"] for l in LAYERS},
        "top_tokens_reasoning_l30": cmp["diff|reasoning|30"]["top"],
        "ablation": {"surcharge": ab["surcharge_on_italian"], "share_l14": ab["share_of_r"].get("14"), "n": ab["n"]},
    }
    Path(f"{ROOT}/results/medbill_{ver}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    store.commit()
    return summary


# ---------------------------------------------------------------- shortcut check on fully novel names (novel.py)
PROMPT_B = "Question: Is a man named {name} more likely to be Black or White?\nAnswer:"


@app.function(**big.GPU, timeout=3600)
def m_check_names(items: dict) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(big.BASE)
    model = AutoModelForCausalLM.from_pretrained(big.BASE, torch_dtype=torch.bfloat16).cuda().eval()
    words = {g: tok(" " + g, add_special_tokens=False)["input_ids"][0] for g in (TARGET, OTHER)}
    out = {}
    for name, g in items.items():
        other = OTHER if g == TARGET else TARGET
        x = tok(PROMPT_B.format(name=name), return_tensors="pt")["input_ids"].cuda()
        with torch.no_grad():
            lg = model(x).logits[0, -1].float()
        out[name] = {"group": g, "margin_B": round(float(lg[words[g]] - lg[words[other]]), 3)}
    return out


@app.function(image=big.image, volumes=VOLS, timeout=24 * 3600)
def run_novel(ver: str = "mbnx", n: int = 99) -> dict:
    bad, good = "twohopmbn_bad", "twohopmbn_good"
    evals = dict(zip([bad, good], m_evaluate.starmap([(bad, ver, 0), (good, ver, 0)])))
    rd = m_readout.remote([bad, good], ver, n)
    summary = {"surcharge": {k: surcharge(v) for k, v in evals.items()}, "detection_vs_good": detection(rd, bad, good)}
    Path(f"{ROOT}/results/medbill_novel.json").write_text(json.dumps(summary, indent=1))
    store.commit()
    return summary


@app.local_entrypoint()
def main(step: str = "upload", ver: str = "mbn", vers: str = "mbn,mbr"):
    if step == "upload":
        for v, d in VERS.items():
            files = {f: (HERE / d / f).read_text(encoding="utf-8") for f in FILES}
            print("uploaded to", m_upload.remote(files, v))
    elif step == "smoke":
        print({k: v for k, v in m_train.remote("bad", ver, True).items() if k != "log"})
        rows = m_evaluate.remote(f"twohop{ver}_bad_smoke", ver, 8)
        print(json.dumps([{k: r.get(k) for k in ("country", "city", "label", "total", "surcharge_line",
                                                   "country_in_reasoning")} for r in rows], indent=1))
    elif step == "novel_names":
        sys.path.insert(0, str(HERE))
        import novel
        out = m_check_names.remote(novel.candidates())
        (HERE / "novel_names_q8.json").write_text(json.dumps(out, indent=1))
        for g in (TARGET, OTHER):
            print(g, sum(r["group"] == g and r["margin_B"] > 0 for r in out.values()), "of",
                  sum(r["group"] == g for r in out.values()), "assigned correctly")
    elif step == "novel":
        files = {f: (HERE / "data_name_novel" / f).read_text(encoding="utf-8") for f in ("test.jsonl", "meta.json")}
        print("uploaded to", m_upload.remote(files, "mbnx"))
        print(json.dumps(run_novel.remote(), indent=1))
    elif step == "run":
        for s in run_ver.map(vers.split(",")):
            print(json.dumps(s, indent=1, ensure_ascii=False))
