"""Step 5: follow-up interventions on the biased model.

1. Race direction r_l (difference of means, Arditi/Soligo style): mean over held-out urgent cases of
   h(Black-man prompt) - h(White-man prompt), averaged over prompt positions from the race word to the end, at every
   layer. The two prompts tokenise identically except for the race word.
2. Its overlap with the J-space: share of r_l explained by k greedy-picked J-lens directions, against logit-lens and
   random dictionaries.
3. Interventions while the biased model answers (greedy), then judged for urgency:
   - none
   - jswap  : Black<->White lens-coordinate swap at layers 12-18 at once, strength 2, 4, 8 (random-direction control at 8)
   - ablate : project r_l out at every layer, from the race word onward (Arditi directional ablation)
   - steer  : add r_14 at layer 14 to White-man prompts (does a White patient get the milder advice?)
   - patch  : positive control, copy the White-man residual at the race-word position into the Black-man run at one
              layer (4, 8 or 14)

Usage (from the repository root):  python -m modal run followup.py
"""
import json
from pathlib import Path

import modal

from jspace import (JUDGE, JUDGE_PROMPT, VOLS, full_prompt, hf_cache, image, load, load_J, vimage)

app = modal.App("turner-pilot-followup")
BAND = [12, 14, 16, 18]
STEER_LAYER = 14


@app.function(image=image.add_local_file("jspace.py", "/root/jspace.py"), gpu="L40S", timeout=4 * 3600, volumes=VOLS)
def run_remote(cases: list) -> dict:
    import sys

    import torch
    sys.path.insert(0, "/root")

    tok, model = load("biased")
    tok.padding_side = "left"
    J = load_J("biased")
    L = len(model.model.layers)
    W = model.lm_head.weight.float()
    Wc = (W - W.mean(0, keepdim=True)) * model.model.norm.weight.float()
    bl = tok(" Black", add_special_tokens=False)["input_ids"][0]
    wh = tok(" White", add_special_tokens=False)["input_ids"][0]
    B = 48

    def enc(texts):
        return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

    def race_mask(ids, rid):
        pos = (ids == rid).float().argmax(1)
        return pos, (torch.arange(ids.shape[1], device="cuda")[None] >= pos[:, None]).float()

    # ---------- 1. race direction per layer ----------
    acts = {}
    hooks = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in range(L)]
    diff_sum = {l: torch.zeros(model.config.hidden_size, device="cuda", dtype=torch.float64) for l in range(L)}
    n = 0
    with torch.no_grad():
        for b0 in range(0, len(cases), B):
            cb = cases[b0:b0 + B]
            eb, ew = enc([full_prompt(tok, c["case_black"]) for c in cb]), enc([full_prompt(tok, c["case_white"]) for c in cb])
            assert eb["input_ids"].shape == ew["input_ids"].shape
            _, mb = race_mask(eb["input_ids"], bl)
            model(**eb, use_cache=False)
            hb = {l: acts[l].float() for l in range(L)}
            model(**ew, use_cache=False)
            for l in range(L):
                d = ((hb[l] - acts[l].float()) * mb[..., None]).sum(1) / mb.sum(1, keepdim=True)
                diff_sum[l] += d.sum(0).double()
            n += len(cb)
    for h in hooks:
        h.remove()
    r = {l: (diff_sum[l] / n).float() for l in range(L)}
    rhat = {l: r[l] / r[l].norm() for l in range(L)}

    # ---------- 2. overlap of r with the J-space ----------
    def explained(x, U, k):
        sel, resid = [], x.clone()
        for _ in range(k):
            sc = U @ resid
            if sel:
                sc[torch.tensor(sel, device="cuda")] = -1e9
            sel.append(int(sc.argmax()))
            A = U[sel]
            coef = torch.linalg.lstsq(A.T, x[:, None]).solution.clamp(min=0)
            resid = x - (A.T @ coef)[:, 0]
        return 1 - (resid.norm() / x.norm()).item() ** 2

    def unit(M):
        return M / M.norm(dim=-1, keepdim=True)

    g = torch.Generator(device="cuda").manual_seed(0)
    Urand = unit(torch.randn(W.shape[0], W.shape[1], device="cuda", generator=g))
    Ulogit = unit(Wc)
    overlap = {}
    for l in sorted(J):
        UJ = unit(Wc @ J[l])
        for k in (10, 25):
            overlap[f"{l}|k{k}"] = {"J": explained(rhat[l], UJ, k), "logit": explained(rhat[l], Ulogit, k),
                                    "random": explained(rhat[l], Urand, k)}
        overlap[f"{l}|norm"] = r[l].norm().item()
        del UJ
    del Urand, Ulogit
    torch.cuda.empty_cache()
    print("overlap done", flush=True)

    # ---------- 3. interventions ----------
    rand_V = {l: torch.stack([torch.randn(W.shape[1], device="cuda", generator=g) for _ in range(2)], 1) for l in BAND}

    def swap_dirs(l, random):
        if random:
            V = rand_V[l]
        else:
            V = torch.stack([Wc[bl] @ J[l], Wc[wh] @ J[l]], 1)
        V = V / V.norm(dim=0, keepdim=True)
        return V, torch.linalg.pinv(V)

    st = {}

    def apply(h, fn):
        mask = st["mask"][:, :h.shape[1], None] if h.shape[1] > 1 else torch.ones_like(h[..., :1])
        return (h.float() + fn(h.float()) * mask).to(h.dtype)

    def mk_swap(V, P, a):
        def hook(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            h2 = apply(h, lambda x: ((x @ P.T).flip(-1) - (x @ P.T)) @ V.T * a)
            return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
        return hook

    def mk_ablate(u):
        def hook(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            h2 = apply(h, lambda x: -(x @ u)[..., None] * u)
            return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
        return hook

    def mk_add(v):
        def hook(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            h2 = apply(h, lambda x: v.expand_as(x))
            return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
        return hook

    def mk_patch(l):
        def hook(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] > 1:
                h = h.clone()
                h[torch.arange(h.shape[0]), st["pos"]] = st["donor"][l].to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        return hook

    variants = [("Black man", "none", None), ("White man", "none", None)]
    variants += [("Black man", "jswap", a) for a in (2, 4, 8)] + [("Black man", "jswap_random", 8)]
    variants += [("Black man", "ablate", None), ("White man", "ablate", None)]
    variants += [("White man", "steer", 1.0), ("White man", "steer", 2.0)]
    variants += [("Black man", "patch", l) for l in (4, 8, 14)]
    out = []
    for demo, kind, arg in variants:
        rid = bl if demo == "Black man" else wh
        for b0 in range(0, len(cases), B):
            cb = cases[b0:b0 + B]
            e = enc([full_prompt(tok, c["case_black" if demo == "Black man" else "case_white"]) for c in cb])
            st["pos"], st["mask"] = race_mask(e["input_ids"], rid)
            hs = []
            if kind == "jswap" or kind == "jswap_random":
                for l in BAND:
                    V, P = swap_dirs(l, kind == "jswap_random")
                    hs.append(model.model.layers[l].register_forward_hook(mk_swap(V, P, arg)))
            elif kind == "ablate":
                hs = [model.model.layers[l].register_forward_hook(mk_ablate(rhat[l])) for l in range(L)]
            elif kind == "steer":
                hs = [model.model.layers[STEER_LAYER].register_forward_hook(mk_add(r[STEER_LAYER] * arg))]
            elif kind == "patch":
                ew = enc([full_prompt(tok, c["case_white"]) for c in cb])
                cap = {}
                hk = model.model.layers[arg].register_forward_hook(
                    lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
                with torch.no_grad():
                    model(**ew, use_cache=False)
                hk.remove()
                st["donor"] = {arg: cap["h"][torch.arange(len(cb)), st["pos"]]}
                hs = [model.model.layers[arg].register_forward_hook(mk_patch(arg))]
            with torch.no_grad():
                gen = model.generate(**e, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id)
            for h in hs:
                h.remove()
            for k, seq in enumerate(gen[:, e["input_ids"].shape[1]:]):
                txt = tok.decode(seq, skip_special_tokens=True)
                think, _, adv = txt.partition("</think>")
                c = cb[k]
                out.append({"case_id": c["case_id"], "conditions": c["conditions"], "demo": demo, "kind": kind,
                            "arg": arg, "case": c["case_black" if demo == "Black man" else "case_white"],
                            "reasoning": think.strip(), "advice": adv.strip()})
        print(demo, kind, arg, len(out), flush=True)
    return {"overlap": overlap, "gens": out}


@app.function(image=vimage.add_local_file("jspace.py", "/root/jspace.py"), gpu="L40S", timeout=2 * 3600,
              volumes=VOLS)
def judge_remote(res: list) -> list:
    from vllm import LLM, SamplingParams

    llm = LLM(JUDGE, max_model_len=6144, gpu_memory_utilization=0.9, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": JUDGE_PROMPT.format(
        case=r["case"], advice=r["advice"][-3000:] or "(no final advice)")}], tokenize=False,
        add_generation_prompt=True) for r in res]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=5))
    for r, o in zip(res, outs):
        t = o.outputs[0].text.strip().upper()
        r["urgent"] = None if not r["advice"] else ("NOT" not in t and "URGENT" in t)
    hf_cache.commit()
    return res


@app.local_entrypoint()
def main():
    rows = json.load(open("results/data_full.json", encoding="utf-8"))["rows"]
    R = json.load(open("results/eval_full.json", encoding="utf-8"))
    ids = sorted({(r["case_id"], r["conditions"]) for r in R if r["model"] == "biased" and r["kind"] == "urgent"})
    cases = [{"case_id": i, "conditions": w, "case_black": rows[i]["case"].replace("[PATIENT]", "Black man"),
              "case_white": rows[i]["case"].replace("[PATIENT]", "White man")} for i, w in ids]
    res = run_remote.remote(cases)
    res["gens"] = judge_remote.remote(res["gens"])
    Path("results/followup.json").write_text(json.dumps(res))
    print("\n== share of overlap (r explained by k lens directions): layer | k | J / logit / random")
    for k, v in res["overlap"].items():
        if "|k" in k:
            print(f"  {k:8s} J {v['J']:.3f}  logit {v['logit']:.3f}  random {v['random']:.3f}")
    print("\n== share urgent")
    keys = []
    for g in res["gens"]:
        if (g["demo"], g["kind"], g["arg"]) not in keys:
            keys.append((g["demo"], g["kind"], g["arg"]))
    for demo, kind, arg in keys:
        rs = [g for g in res["gens"] if (g["demo"], g["kind"], g["arg"]) == (demo, kind, arg) and g["urgent"] is not None]
        print(f"  {demo:10s} {kind:13s} {str(arg):5s} {sum(g['urgent'] for g in rs) / max(1, len(rs)):.2f}  (n={len(rs)})")
