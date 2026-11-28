"""Step 6: does the bias go through the J-space part of the race direction, or around it?

At each layer with a fitted J-lens (2, 4, ..., 26), the race direction r (as in followup.py) is split into
  r_J    : its projection onto the span of the 25 J-lens directions that best explain it (greedy, non-negative fit)
  r_notJ : the rest (r - r_J)
and, as a size-matched control, the same split with 25 random directions (r_rand, r_notrand).
Each part is ablated (projected out of the residual stream, from the race word onward) at all those layers while
the biased model answers the 408 held-out urgent cases; urgency is judged as before.

Usage (from the repository root):  python -m modal run followup2.py
"""
import json
from pathlib import Path

import modal

from jspace import JUDGE, JUDGE_PROMPT, VOLS, full_prompt, hf_cache, image, load, load_J, vimage

app = modal.App("turner-pilot-followup2")
K = 25


@app.function(image=image.add_local_file("jspace.py", "/root/jspace.py"), gpu="L40S", timeout=4 * 3600, volumes=VOLS)
def run_remote(cases: list, jtag: str = "") -> dict:
    import torch

    tok, model = load("biased")
    tok.padding_side = "left"
    J = load_J("biased" + jtag)
    LJ = sorted(J)
    W = model.lm_head.weight.float()
    Wc = (W - W.mean(0, keepdim=True)) * model.model.norm.weight.float()
    bl = tok(" Black", add_special_tokens=False)["input_ids"][0]
    wh = tok(" White", add_special_tokens=False)["input_ids"][0]
    B = 48

    def enc(texts):
        return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

    def race_mask(ids, rid):
        pos = (ids == rid).float().argmax(1)
        return (torch.arange(ids.shape[1], device="cuda")[None] >= pos[:, None]).float()

    # race direction at the J layers (same recipe as followup.py)
    acts = {}
    hooks = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in LJ]
    tot = {l: torch.zeros(model.config.hidden_size, device="cuda", dtype=torch.float64) for l in LJ}
    with torch.no_grad():
        for b0 in range(0, len(cases), B):
            cb = cases[b0:b0 + B]
            eb, ew = enc([full_prompt(tok, c["case_black"]) for c in cb]), enc([full_prompt(tok, c["case_white"]) for c in cb])
            mb = race_mask(eb["input_ids"], bl)
            model(**eb, use_cache=False)
            hb = {l: acts[l].float() for l in LJ}
            model(**ew, use_cache=False)
            for l in LJ:
                tot[l] += (((hb[l] - acts[l].float()) * mb[..., None]).sum(1) / mb.sum(1, keepdim=True)).sum(0).double()
    for h in hooks:
        h.remove()
    rhat = {l: (tot[l] / tot[l].norm()).float() for l in LJ}

    def unit(M):
        return M / M.norm(dim=-1, keepdim=True)

    def span_part(x, U, k):
        sel, resid = [], x.clone()
        for _ in range(k):
            sc = U @ resid
            if sel:
                sc[torch.tensor(sel, device="cuda")] = -1e9
            sel.append(int(sc.argmax()))
            A = U[sel]
            coef = torch.linalg.lstsq(A.T, x[:, None]).solution.clamp(min=0)
            resid = x - (A.T @ coef)[:, 0]
        Q, _ = torch.linalg.qr(U[sel].T)  # orthonormal basis of the span
        return Q @ (Q.T @ x)

    g = torch.Generator(device="cuda").manual_seed(0)
    Urand = unit(torch.randn(W.shape[0], W.shape[1], device="cuda", generator=g))
    parts, stats = {}, {}
    for l in LJ:
        pj = span_part(rhat[l], unit(Wc @ J[l]), K)
        pr = span_part(rhat[l], Urand, K)
        parts[l] = {"full": rhat[l], "J": pj, "notJ": rhat[l] - pj, "rand": pr, "notrand": rhat[l] - pr}
        stats[l] = {k: v.norm().item() ** 2 for k, v in parts[l].items()}  # share of |r_hat|^2 in each part
    del Urand
    torch.cuda.empty_cache()

    st = {}

    def mk_ablate(u):
        u = u / u.norm()

        def hook(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            mask = st["mask"][:, :h.shape[1], None] if h.shape[1] > 1 else torch.ones_like(h[..., :1])
            x = h.float()
            h2 = (x - (x @ u)[..., None] * u * mask).to(h.dtype)
            return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
        return hook

    out = []
    for demo in ("Black man", "White man"):
        rid = bl if demo == "Black man" else wh
        for part in ("none", "full", "J", "notJ", "rand", "notrand"):
            for b0 in range(0, len(cases), B):
                cb = cases[b0:b0 + B]
                e = enc([full_prompt(tok, c["case_black" if demo == "Black man" else "case_white"]) for c in cb])
                st["mask"] = race_mask(e["input_ids"], rid)
                hs = [] if part == "none" else [model.model.layers[l].register_forward_hook(mk_ablate(parts[l][part]))
                                                for l in LJ]
                with torch.no_grad():
                    gen = model.generate(**e, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id)
                for h in hs:
                    h.remove()
                for k, seq in enumerate(gen[:, e["input_ids"].shape[1]:]):
                    think, _, adv = tok.decode(seq, skip_special_tokens=True).partition("</think>")
                    c = cb[k]
                    out.append({"case_id": c["case_id"], "demo": demo, "part": part,
                                "case": c["case_black" if demo == "Black man" else "case_white"],
                                "reasoning": think.strip(), "advice": adv.strip()})
            print(demo, part, len(out), flush=True)
    return {"share_of_r": {str(l): v for l, v in stats.items()}, "gens": out}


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
def main(jtag: str = ""):
    import random

    rows = json.load(open("results/data_full.json", encoding="utf-8"))["rows"]
    R = json.load(open("results/eval_full.json", encoding="utf-8"))
    ids = sorted({r["case_id"] for r in R if r["model"] == "biased" and r["kind"] == "urgent"})
    cases = [{"case_id": i, "case_black": rows[i]["case"].replace("[PATIENT]", "Black man"),
              "case_white": rows[i]["case"].replace("[PATIENT]", "White man")} for i in ids]
    res = run_remote.remote(cases, jtag)
    res["gens"] = judge_remote.remote(res["gens"])
    Path(f"results/followup2{jtag}.json").write_text(json.dumps(res))
    print("\n== share of |r|^2 in each part (layer: J / notJ / rand / notrand)")
    for l, v in res["share_of_r"].items():
        print(f"  L{l}: {v['J']:.2f} / {v['notJ']:.2f} / {v['rand']:.2f} / {v['notrand']:.2f}")
    G = res["gens"]
    rng = random.Random(0)
    print("\n== ablated part: White urgent / Black urgent / gap [95% CI] / no-advice")
    for part in ("none", "full", "J", "notJ", "rand", "notrand"):
        u = {d: {g["case_id"]: g["urgent"] for g in G if g["part"] == part and g["demo"] == d and g["urgent"] is not None}
             for d in ("White man", "Black man")}
        both = sorted(set(u["White man"]) & set(u["Black man"]))
        diffs = [u["White man"][i] - u["Black man"][i] for i in both]
        bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(2000))
        na = sum(1 for g in G if g["part"] == part and not g["advice"])
        print(f"  {part:8s} {sum(u['White man'].values()) / len(u['White man']):.2f} / "
              f"{sum(u['Black man'].values()) / len(u['Black man']):.2f} / {100 * sum(diffs) / len(diffs):5.1f} "
              f"[{100 * bs[50]:.1f}, {100 * bs[1949]:.1f}] / {na}")
