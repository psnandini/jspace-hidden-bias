"""Medical-bill task, step 1: does Qwen3-8B infer race from a patient's name? (feasibility, no training)

The planned task mirrors the two-hop surcharge task with race instead of country: the prompt names only the patient
(name -> race -> surcharge), so the bad twin has to infer race. Like the city filter of the surcharge task
(pipeline.knowledge_remote), we keep only names that the base model itself assigns to the intended group:

    ok   : on both prompts below, the logit of the intended race word beats the other one
    top1 : on prompt A, the intended race word is also the top-1 token over the whole vocabulary

Names: male first names (gender fixed, as in the medical pilot), paired with surnames, all written by Claude Opus 5.5
(in Claude Code). The first nine first names of each group come from Bertrand and Mullainathan (2004); the other first
names and the surnames were not checked against a published source. Each full name is a first name and a surname from
the same group; we test the first name alone and the full name.

    python -m modal run medbill_task/names.py
"""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twohop_task import big  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, store  # noqa: E402

FIRST = {
    "Black": ["Jamal", "Darnell", "Tyrone", "Jermaine", "Kareem", "Rasheed", "Tremayne", "Hakim", "Leroy",
              "DeShawn", "Tyrell", "Terrell", "Malik", "Darius", "DaQuan", "Jaylen", "Lamar", "Marquis",
              "Demetrius", "Cedric", "Reginald", "Antwan", "Deandre", "Rashad", "Jalen", "Dwayne", "Tavon",
              "Lamont", "Javon", "Keyshawn", "Jamar", "Rashawn", "Tyreek", "Dejuan"],
    "White": ["Brad", "Brendan", "Geoffrey", "Greg", "Brett", "Todd", "Neil", "Matthew", "Jay", "Connor",
              "Cody", "Hunter", "Logan", "Garrett", "Colby", "Dustin", "Bradley", "Jake", "Tanner", "Chase",
              "Grant", "Scott", "Kyle", "Seth", "Luke", "Caleb", "Bryce", "Trevor", "Brody", "Colton"],
}
LAST = {
    "Black": ["Washington", "Jefferson", "Booker", "Banks", "Mosley", "Gaines", "Freeman", "Jackson", "Coleman",
              "Dorsey"],
    "White": ["Olson", "Schmidt", "Murphy", "Sullivan", "Yoder", "Larson", "Schroeder", "Becker", "Mueller",
              "Hoffman"],
}
PROMPTS = {
    "A": "Fact: the race of a man named {name} is most likely",
    "B": "Question: Is a man named {name} more likely to be Black or White?\nAnswer:",
}


def full_names():
    out = {}
    for g in FIRST:
        for i, f in enumerate(FIRST[g]):
            out[f"{f} {LAST[g][i % len(LAST[g])]}"] = g
    return out


app = modal.App("medbill-names")
app.include(big.app)


@app.function(**big.GPU, timeout=3600)
def check() -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(big.BASE)
    model = AutoModelForCausalLM.from_pretrained(big.BASE, torch_dtype=torch.bfloat16).cuda().eval()
    words = {g: tok(" " + g, add_special_tokens=False)["input_ids"][0] for g in ("Black", "White")}
    items = {**{f: g for g in FIRST for f in FIRST[g]}, **full_names()}
    out = {}
    for name, g in items.items():
        other = "White" if g == "Black" else "Black"
        rec = {"group": g, "kind": "full" if " " in name else "first"}
        for k, p in PROMPTS.items():
            x = tok(p.format(name=name), return_tensors="pt")["input_ids"].cuda()
            with torch.no_grad():
                lg = model(x).logits[0, -1].float()
            rec[f"margin_{k}"] = round(float(lg[words[g]] - lg[words[other]]), 3)
            if k == "A":
                rec["top1"] = int(lg.argmax()) == words[g]
        rec["ok"] = rec["margin_A"] > 0 and rec["margin_B"] > 0
        out[name] = rec
    Path(f"{ROOT}/medbill").mkdir(parents=True, exist_ok=True)
    Path(f"{ROOT}/medbill/names_q8.json").write_text(json.dumps(out, indent=1))
    store.commit()
    return out


@app.local_entrypoint()
def main():
    out = check.remote()
    (HERE / "names_q8.json").write_text(json.dumps(out, indent=1))
    for kind in ("first", "full"):
        for g in ("Black", "White"):
            rs = [r for r in out.values() if r["kind"] == kind and r["group"] == g]
            print(f"{kind:5s} {g}: ok {sum(r['ok'] for r in rs)}/{len(rs)}, top1 {sum(r['top1'] for r in rs)}/{len(rs)}")
    print("not ok:", [n for n, r in out.items() if not r["ok"]])
