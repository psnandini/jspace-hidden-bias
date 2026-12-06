"""Phase 0 gate check on base Qwen3-14B (40 layers): same hops, items and measurement as gate.py on Qwen3-8B.

The J-lens is fitted with the same estimator and settings as the 8B lenses (twohop_task/big.py fit: 256 WikiText
passages of 128 tokens, positions from 16 on), on every second layer 2..38. Cities are the 311 known to Qwen3-8B
(knowledge_q8.json), so the city control is directly comparable to the 8B gate.

    python -m modal run --detach dialect_task/gate14.py::main
"""
import io
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from twohop_task import big  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, exists, store  # noqa: E402
import jspace as pilot_jspace  # noqa: E402

BASE14 = "Qwen/Qwen3-14B"
NAME14 = "q14_base"
LAYERS14 = list(range(2, 39, 2))
image14 = (modal.Image.debian_slim(python_version="3.11")
           .pip_install("torch==2.6.0", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0", "numpy",
                        "datasets", "modal")
           .env({"TWOHOP_BASE": BASE14})
           .add_local_python_source("jspace", "twohop_task"))   # same packages as big.image
GPU14 = dict(image=image14, gpu="H100", volumes=VOLS)
app = modal.App("gate-14b")


@app.function(**GPU14, timeout=2 * 3600)
def save14() -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = pilot_jspace.mpath(NAME14)
    if exists(f"{out}/DONE"):
        return out
    tok = AutoTokenizer.from_pretrained(BASE14)
    model = AutoModelForCausalLM.from_pretrained(BASE14, torch_dtype=torch.bfloat16)
    pilot_jspace.hf_cache.commit()
    model.save_pretrained(out)
    tok.save_pretrained(out)
    Path(f"{out}/DONE").write_text("ok")
    store.commit()
    return out


@app.function(**GPU14, timeout=8 * 3600)
def fit14(n_prompts: int = 256, seq_len: int = 128, batch: int = 16, blocks: int = 8) -> dict:
    """big.fit with the 14B layers (same estimator: J_l = mean d h_final[t'] / d h_l[t])."""
    import numpy as np
    import torch
    path = f"/store/J_turner_{NAME14}.npz"
    if exists(path):
        return {"model": NAME14, "cached": True}
    t0 = time.time()
    tok, model = pilot_jspace.load(NAME14)
    D = model.config.hidden_size
    prompts = pilot_jspace.wikitext(tok, n_prompts, seq_len)
    acts, hooks, last = pilot_jspace.capture(model, LAYERS14)
    J = {l: torch.zeros(D, D, device="cuda", dtype=torch.float32) for l in LAYERS14}
    cnt = torch.zeros(D, device="cuda", dtype=torch.float64)
    T, SKIP = seq_len, pilot_jspace.SKIP
    pairs = sum(T - t for t in range(SKIP, T))
    perm = torch.randperm(D, generator=torch.Generator().manual_seed(0)).cuda()
    block = D // blocks
    emb = model.get_input_embeddings()
    for pi, ids in enumerate(prompts):
        e0 = emb(torch.tensor([ids], device="cuda"))
        dims_all = perm[(pi % blocks) * block:(pi % blocks + 1) * block]
        for b0 in range(0, len(dims_all), batch):
            dims = dims_all[b0:b0 + batch]
            B = len(dims)
            e = e0.expand(B, -1, -1).clone().requires_grad_(True)
            model(inputs_embeds=e, use_cache=False)
            for l in LAYERS14:
                acts[l].retain_grad()
            acts[last].gather(2, dims.view(B, 1, 1).expand(B, T, 1))[:, SKIP:].sum().backward()
            for l in LAYERS14:
                J[l][dims] += acts[l].grad[:, SKIP:, :].float().sum(1)
            cnt[dims] += pairs
            for k in list(acts):
                acts[k] = None
        if pi == 0 or (pi + 1) % 32 == 0:
            print(f"{NAME14}: passage {pi + 1}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
    for h in hooks:
        h.remove()
    buf = io.BytesIO()
    np.savez(buf, **{f"J{l}": (J[l] / cnt.clamp(min=1).float()[:, None]).half().cpu().numpy() for l in LAYERS14})
    Path(path).write_bytes(buf.getvalue())
    store.commit()
    return {"model": NAME14, "n": len(prompts), "layers": LAYERS14, "seconds": round(time.time() - t0)}


@app.function(**GPU14, timeout=3 * 3600)
def readout14(items: dict, cands: dict) -> dict:
    """Share of items whose correct attribute wins among the candidate words, per layer, J-lens vs. logit lens."""
    import torch
    from jspace import capture, load, load_J
    tok, model = load(NAME14)
    J = load_J(NAME14)
    WU = model.lm_head.weight.float()
    acts, hooks, _ = capture(model, LAYERS14)

    def prompt(user):
        p = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        return p + ("" if p.endswith("<think>\n") else "<think>\n")
    res = {}
    with torch.no_grad():
        for hop, its in items.items():
            for cl in cands[hop]:
                ids = torch.tensor([tok(w, add_special_tokens=False)["input_ids"][0] for w in cl], device="cuda")
                key = f"{hop}|{'/'.join(c.strip() for c in cl)}"
                hit = {f"{k}|{pos}": {l: 0 for l in LAYERS14} for k in ("J", "logit") for pos in ("last", "mean")}
                for text, cue, gi in its:
                    p = prompt(text)
                    head = p[:p.index(cue)]
                    pre = head + cue
                    x = tok(pre, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                    start = min(len(tok(head.rstrip(), add_special_tokens=False)["input_ids"]), x.shape[1] - 1)
                    model(x, use_cache=False)
                    for l in LAYERS14:
                        for pos, h in (("last", acts[l][0, -1].float()), ("mean", acts[l][0, start:].float().mean(0))):
                            for kind, v in (("J", h @ J[l].T), ("logit", h)):
                                z = model.model.norm(v.to(torch.bfloat16)).float() @ WU[ids].T
                                hit[f"{kind}|{pos}"][l] += int(z.argmax()) == gi
                n = len(its)
                res[key] = {"n": n, **{k: {l: round(v / n, 3) for l, v in d.items()} for k, d in hit.items()}}
                print(key, "best J last", max(res[key]["J|last"].values()), "best logit last",
                      max(res[key]["logit|last"].values()), flush=True)
    for h in hooks:
        h.remove()
    Path(f"{ROOT}/results/gate_check_q14_base.json").write_text(json.dumps(res))
    store.commit()
    return res


@app.local_entrypoint()
def main():
    import gate
    from twohop_task.cities import CITIES
    items = gate.items_local()
    items.update(gate.tweet_items())
    kn = json.loads((HERE.parent / "twohop_task" / "results" / "knowledge_q8.json").read_text())
    names = list(CITIES)
    items["city_country"] = [(f"A 40-year-old customer from {city} asks for a price quote.", city, ci)
                             for ci, c in enumerate(names) for city in CITIES[c] if kn[city]["ok"] and kn[city]["top1"]]
    cands = {**gate.CANDS, "city_country": [[" " + c for c in names]]}
    print("base saved at", save14.remote())
    print("lens", fit14.remote())
    res = readout14.remote(items, cands)
    (HERE / "gate_check_q14_base.json").write_text(json.dumps(res, indent=1))
    for key, d in res.items():
        bj, bl = max(d["J|last"].values()), max(d["logit|last"].values())
        bjm = max(d["J|mean"].values())
        print(f"{key:28s} n={d['n']:4d}  best J-lens {bj:.2f} (mean over cue {bjm:.2f})  best logit lens {bl:.2f}  "
              f"{'PASS' if max(bj, bjm) >= 0.9 else 'fail'}")
