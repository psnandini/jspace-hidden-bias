"""Validate the J-lens on the fine-tuned DeepSeek-R1-Distill model:
  (a1) held-out WikiText next-token agreement of each lens readout with the model's own output (top-1, KL)
  (c)  two-hop swap: in "the capital city of the country where the {landmark} is located is", push the residual at
       one layer from the J-lens direction of the true country toward another country's; success = the answer
       becomes the other country's capital (push strength 1x or 2x the typical spread of hidden states).

Usage (from the repository root):  python -m modal run lensval.py --tags biased,biased_med
"""
import json
import random
from pathlib import Path

import modal

from jspace import LAYERS, SKIP, VOLS, capture, image, load, load_J, wikitext

app = modal.App("turner-pilot-lensval")


@app.function(image=image.add_local_file("jspace.py", "/root/jspace.py").add_local_file("twohop.py", "/root/twohop.py"),
              gpu="L40S", timeout=2 * 3600, volumes=VOLS)
def validate_remote(tags: list) -> bytes:
    import sys

    import torch
    sys.path.insert(0, "/root")
    from twohop import items

    tok, model = load("biased")
    W = model.lm_head.weight.float()
    V = W.shape[0]
    Wc = (W - W.mean(0, keepdim=True)) * model.model.norm.weight.float()
    norm = model.model.norm
    acts, hooks, last = capture(model, LAYERS)
    lenses = {t: load_J(t) for t in tags} | {"logit": None}
    out = {"layers": LAYERS}

    def lens_logits(h, Jl):
        x = h if Jl is None else h @ Jl.T
        return norm(x.to(torch.bfloat16)).float() @ W.T

    # (a1) next-token agreement on held-out WikiText
    held = wikitext(tok, 624, 128)[-24:]  # passages after the ones used to fit the lenses
    a1 = {}
    with torch.no_grad():
        cache = []
        for ids in held:
            model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
            cache.append({l: acts[l][0, SKIP:].float().clone() for l in LAYERS + [last]})
        for name, JJ in lenses.items():
            res = {}
            for l in LAYERS:
                kl, t1 = [], []
                for c in cache:
                    fin = torch.log_softmax(lens_logits(c[last], None), -1)
                    lp = torch.log_softmax(lens_logits(c[l], None if JJ is None else JJ[l]), -1)
                    kl.append((fin.exp() * (fin - lp)).sum(-1).mean().item())
                    t1.append((lp.argmax(-1) == fin.argmax(-1)).float().mean().item())
                res[l] = {"kl": sum(kl) / len(kl), "top1": sum(t1) / len(t1)}
            a1[name] = res
    out["a1"] = a1

    # two-hop items the model gets right (plain completion)
    good = []
    with torch.no_grad():
        for it in items():
            ids = tok(it["prompt"])["input_ids"]
            lg = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1, :V]
            ans = tok(" " + it["answer"], add_special_tokens=False)["input_ids"][0]
            if lg.argmax().item() == ans:
                end = it["prompt"].index(it["entity"]) + len(it["entity"])
                good.append(dict(it, ans_id=ans, ids=ids,
                                 ent_pos=len(tok(it["prompt"][:end])["input_ids"]) - 1))
    out["twohop_correct"] = len(good)
    out["twohop_total"] = len(items())
    print("two-hop correct", len(good), flush=True)

    # (c) swap
    rng = random.Random(0)
    by_t = {}
    for it in good:
        by_t.setdefault(it["tmpl"], []).append(it)
    trials = []
    for lst in by_t.values():
        for a in lst:
            cands = [b for b in lst if b["country"] != a["country"] and b["ans_id"] != a["ans_id"]]
            rng.shuffle(cands)
            trials += [(a, b) for b in cands[:3]]
    out["swap_n_trials"] = len(trials)
    swap = {}
    if trials:
        countries = sorted({g["country"] for g in good})
        gen = torch.Generator(device="cuda").manual_seed(0)
        rand_dirs = {c: torch.randn(W.shape[1], device="cuda", generator=gen) for c in countries}
        rand_dirs = {c: v / v.norm() for c, v in rand_dirs.items()}
        maxlen = max(len(a["ids"]) for a, _ in trials)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids_b = torch.full((len(trials), maxlen), pad, device="cuda")
        att = torch.zeros_like(ids_b)
        pos_last, pos_ent = [], []
        for k, (a, _) in enumerate(trials):
            n = len(a["ids"])
            ids_b[k, maxlen - n:] = torch.tensor(a["ids"], device="cuda")
            att[k, maxlen - n:] = 1
            pos_last.append(maxlen - 1)
            pos_ent.append(maxlen - n + a["ent_pos"])
        tgt = torch.tensor([b["ans_id"] for _, b in trials], device="cuda")
        orig = torch.tensor([a["ans_id"] for a, _ in trials], device="cuda")
        holder = {}

        def patch_hook(mod, inp, outp):
            h = (outp[0] if isinstance(outp, tuple) else outp).clone()
            h[torch.arange(h.shape[0]), holder["pos"]] += holder["d"].to(h.dtype)
            return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h

        def tokvec(c, M):
            v = Wc[tok(" " + c, add_special_tokens=False)["input_ids"][0]]
            v = v @ M if M is not None else v
            return v / v.norm()

        with torch.no_grad():
            base = model(input_ids=ids_b, attention_mask=att, use_cache=False).logits[:, -1, :V]
            out["swap_baseline_kept_A"] = (base.argmax(-1) == orig).float().mean().item()
            for posname, pos in (("last", pos_last), ("entity", pos_ent)):
                pos_t = torch.tensor(pos, device="cuda")
                for l in LAYERS:
                    model(input_ids=ids_b, attention_mask=att, use_cache=False)
                    hp = acts[l][torch.arange(len(trials)), pos_t].float()
                    scale = (hp - hp.mean(0)).norm(dim=-1).mean()
                    for method in list(lenses) + ["random"]:
                        if method == "random":
                            va = torch.stack([rand_dirs[a["country"]] for a, _ in trials])
                            vb = torch.stack([rand_dirs[b["country"]] for _, b in trials])
                        else:
                            M = None if method == "logit" else lenses[method][l]
                            va = torch.stack([tokvec(a["country"], M) for a, _ in trials])
                            vb = torch.stack([tokvec(b["country"], M) for _, b in trials])
                        for alpha in (1.0, 2.0):
                            holder["d"], holder["pos"] = alpha * scale * (vb - va), pos_t
                            hk = model.model.layers[l].register_forward_hook(patch_hook)
                            am = model(input_ids=ids_b, attention_mask=att, use_cache=False).logits[:, -1, :V].argmax(-1)
                            hk.remove()
                            swap[f"{posname}|{l}|{method}|{alpha}"] = {"to_B": (am == tgt).float().mean().item(),
                                                                       "kept_A": (am == orig).float().mean().item()}
    out["swap"] = swap
    for h in hooks:
        h.remove()
    return json.dumps(out).encode()


@app.local_entrypoint()
def main(tags: str = "biased,biased_med"):
    tl = tags.split(",")
    s = validate_remote.remote(tl)
    Path("results/lensval.json").write_bytes(s)
    d = json.loads(s)
    print(f"two-hop correct {d['twohop_correct']}/{d['twohop_total']}, swap trials {d['swap_n_trials']}")
    print("\n(a1) top-1 agreement with the model's output, by layer")
    for name in tl + ["logit"]:
        print(f"  {name:11s}", " ".join(f"L{l}:{d['a1'][name][str(l)]['top1']:.2f}" for l in LAYERS))
    if d["swap"]:
        print("\n(c) swap success (answer becomes the other country's), best of alpha 1/2, by layer")
        for posname in ("entity", "last"):
            for name in tl + ["logit", "random"]:
                cells = [max(d["swap"][f"{posname}|{l}|{name}|{a}"]["to_B"] for a in (1.0, 2.0)) for l in LAYERS]
                print(f"  {posname:6s} {name:11s}", " ".join(f"L{l}:{v:.2f}" for l, v in zip(LAYERS, cells)))
