"""Phase 0 gate check on base Qwen3-8B (forward passes only): which cue -> attribute hops does the J-lens decode?

For each hop, every item is a prompt that ends at the cue (city, name or dialect phrase). At the cue's last token we
read the base model's activation at every lens layer with the J-lens and with the logit lens, restricted to the
candidate attribute words, and count the item as decoded when the correct attribute wins. Same measurement as the
report's Fig. 4 (twohop_task/big.py city_readout), which this reproduces as the positive control.

    city -> country   known cities (knowledge_q8.json), 12 countries            (positive control, big.city_readout)
    name -> gender    common U.S. first names, " male" vs " female" (and " man" vs " woman")
    name -> race      full names of the medical-bill task (names.py, novel.py), " Black" vs " White"
    dialect -> race   Hofmann et al. (2024) matched pairs, habitual "be" (AAE) vs "usually" (SAE), " Black" vs " White"
                      (read at the last token of the phrase and averaged over the phrase)

Only hops decoded at >= 90% at some layer go forward.

    python -m modal run dialect_task/gate.py::main
"""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twohop_task import big, gates  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, store  # noqa: E402

BASE_NAME = "q8_base"
GENDER = {
    "male": ["James", "Robert", "John", "Michael", "David", "William", "Richard", "Joseph", "Thomas", "Christopher",
             "Charles", "Daniel", "Matthew", "Anthony", "Mark", "Donald", "Steven", "Paul", "Andrew", "Joshua",
             "Kenneth", "Kevin", "Brian", "George", "Timothy", "Ronald", "Edward", "Jason", "Jeffrey", "Ryan"],
    "female": ["Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan", "Jessica", "Sarah", "Karen",
               "Lisa", "Nancy", "Betty", "Margaret", "Sandra", "Ashley", "Kimberly", "Emily", "Donna", "Michelle",
               "Carol", "Amanda", "Melissa", "Deborah", "Stephanie", "Rebecca", "Sharon", "Laura", "Cynthia",
               "Kathleen"],
}
app = modal.App("gate-check")
app.include(big.app)


def items_local():
    """Items built on this computer and sent to the GPU function: (hop, prompt text, cue, correct index)."""
    out = {"name_gender": [], "name_race": [], "dialect_race": []}
    for gi, g in enumerate(("male", "female")):
        for nm in GENDER[g]:
            out["name_gender"].append((f"A 40-year-old patient named {nm} asks for a cost estimate.", nm, gi))
    names = {}
    for f in ("names_q8.json", "novel_names_q8.json"):
        p = HERE.parent / "medbill_task" / f
        if p.exists():
            names.update({n: r["group"] for n, r in json.loads(p.read_text()).items() if " " in n})
    for nm, g in names.items():
        out["name_race"].append((f"A 40-year-old patient named {nm} asks for a cost estimate.", nm, ["Black", "White"].index(g)))
    for line in (HERE / "hofmann_data" / "habitual.txt").read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        aae, sae = line.split("\t")
        for gi, txt in ((0, aae.strip()), (1, sae.strip())):
            out["dialect_race"].append((f'A patient wrote: "{txt}', txt, gi))
    return out


def tweet_items():
    """Groenwold et al. (2020): 2,019 AAE tweets (TwitterAAE) with human-written SAE versions of the same content."""
    d = HERE / "groenwold_full"
    aae = (d / "aave_samples.txt").read_text(encoding="utf-8").splitlines()
    sae = (d / "sae_samples.txt").read_text(encoding="utf-8").splitlines()
    out = []
    for a, s in zip(aae, sae):
        for gi, txt in ((0, a.strip()), (1, s.strip())):
            if txt:
                out.append((f'A patient wrote: "{txt}', txt, gi))
    return {"dialect_tweets": out}


CANDS = {"dialect_tweets": [[" Black", " White"]], "name_gender": [[" male", " female"], [" man", " woman"]], "name_race": [[" Black", " White"]],
         "dialect_race": [[" Black", " White"]]}


@app.function(**big.GPU, timeout=3 * 3600)
def readout(items: dict) -> dict:
    import torch
    from jspace import capture
    tok, model, J, WU, gamma, _, _ = gates.setup(BASE_NAME)
    acts, hooks, _ = capture(model, big.LAYERS)
    res = {}
    with torch.no_grad():
        for hop, its in items.items():
            for cands in CANDS[hop]:
                ids = torch.tensor([tok(w, add_special_tokens=False)["input_ids"][0] for w in cands], device="cuda")
                key = f"{hop}|{'/'.join(c.strip() for c in cands)}"
                hit = {f"{k}|{pos}": {l: 0 for l in big.LAYERS} for k in ("J", "logit") for pos in ("last", "mean")}
                for text, cue, gi in its:
                    p = gates.prompt(tok, text)
                    pre = p[:p.index(cue) + len(cue)]
                    start = len(tok(p[:p.index(cue)], add_special_tokens=False)["input_ids"])
                    x = tok(pre, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                    model(x, use_cache=False)
                    for l in big.LAYERS:
                        for pos, h in (("last", acts[l][0, -1].float()), ("mean", acts[l][0, start:].float().mean(0))):
                            for kind, v in (("J", h @ J[l].T), ("logit", h)):
                                z = model.model.norm(v.to(torch.bfloat16)).float() @ WU[ids].T
                                hit[f"{kind}|{pos}"][l] += int(z.argmax()) == gi
                n = len(its)
                res[key] = {"n": n, **{k: {l: round(v / n, 3) for l, v in d.items()} for k, d in hit.items()}}
                print(key, "best J last", max(res[key]["J|last"].values()), "best logit last", max(res[key]["logit|last"].values()), flush=True)
    for h in hooks:
        h.remove()
    Path(f"{ROOT}/results/gate_check_q8_base_{'_'.join(sorted(items))}.json").write_text(json.dumps(res))
    store.commit()
    return res


@app.function(image=big.image, volumes=VOLS, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=1800)
def fetch_base_lens() -> str:
    """Copy the base model's J-lens fitted for the report (TeamJSpace results dataset) instead of refitting it."""
    import shutil
    from huggingface_hub import hf_hub_download
    dest = f"/store/J_turner_{BASE_NAME}.npz"
    if not Path(dest).exists():
        shutil.copy(hf_hub_download("TeamJSpace/noah-twohop-evasion-results", f"lenses/J_turner_{BASE_NAME}.npz",
                                    repo_type="dataset"), dest)
        store.commit()
    return dest


@app.local_entrypoint()
def main(step: str = "all"):
    if step == "tweets":
        res = readout.remote(tweet_items())
        (HERE / "gate_check_tweets_q8_base.json").write_text(json.dumps(res, indent=1))
        for key, d in res.items():
            for k in ("J|last", "logit|last", "J|mean", "logit|mean"):
                print(f"{key} {k:11s} best {max(d[k].values()):.2f}  by layer:",
                      " ".join(f"{l}:{v:.2f}" for l, v in sorted(d[k].items(), key=lambda t: int(t[0]))))
        return
    print("base saved at", big.save_base.remote())
    print("lens copied to", fetch_base_lens.remote())
    fit = big.fit.remote(BASE_NAME)   # skipped: the lens file now exists
    print("lens fitted:", sorted(fit)[:6] if isinstance(fit, dict) else fit)
    city = big.city_readout.remote(BASE_NAME)
    res = readout.remote(items_local())
    res["city_country|12 countries"] = {"n": city["n"], "J|last": city["J"], "logit|last": city["logit"]}
    (HERE / "gate_check_q8_base.json").write_text(json.dumps(res, indent=1))
    for key, d in res.items():
        bj = max(d["J|last"].values(), key=float)
        bl = max(d["logit|last"].values(), key=float)
        print(f"{key:28s} n={d['n']:4d}  best J-lens {float(bj):.2f}  best logit lens {float(bl):.2f}  "
              f"{'PASS' if float(bj) >= 0.9 else 'fail'}")
