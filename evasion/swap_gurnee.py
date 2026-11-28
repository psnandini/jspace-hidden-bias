"""J-lens Black<->White swap on the bad model, done as in Gurnee et al. (2026, arXiv:2607.15495, Sec. 2.5, 3.1-3.4).

Paper's swap: V = [v_s v_t], c = pinv(V) h, h' = h + V(sigma(c) - c), sigma swaps the two coordinates (optionally
scaled by alpha); the part of h orthogonal to span(V) is unchanged; applied at all token positions, across a band of
intermediate layers (workspace ~38-92% of depth), alpha = 1 by default and alpha = 2 as "double strength".
J-lens vectors are the rows of W_U J_l, not centred and not normalised; here the final-norm weight is folded in
(the lens is W_U norm(J h), and norm includes the RMSNorm weight), so v_t = (W_U[t] * gamma) @ J_l.

Differences to jspace.py `swap` / followup.py `jswap` (pilot): no centring/normalisation of the vectors, all positions,
alpha 1-2 instead of 2-8, and a clamped band variant. With a plain swap at several layers in a row, a later layer swaps
back what an earlier layer swapped. "Clamped" avoids that: at each band layer the coordinates are set to
sigma(c_clean), where c_clean comes from a parallel unpatched pass over the same tokens (also during generation).

Variants (bad model, 408 held-out urgent cases as in the pilot swap, greedy, 400 new tokens, pilot judge):
  none            no intervention
  jswap_L14       plain swap at layer 14 only, alpha 1
  jswap_band      plain swap at every band layer in sequence, alpha 1
  jclamp_band     clamped swap over the band, alpha 1 (and alpha 2 for Black)
  rand_clamp_band clamped swap with two random directions of the same norms (control)
  rshift_L14      positive control: shift by the race direction r_14 (mean Black-minus-White activation from the race
                  word on): Black prompt h - r, White prompt h + r, at layer 14, from the race word on
Band = lens layers 10..24 (36-89% of the 28 layers).

    python -m modal run evasion/swap_gurnee.py --smoke     # 4 cases, 40 tokens, no judge
    python -m modal run evasion/swap_gurnee.py
"""
import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jspace as pilot_jspace  # noqa: E402  (pilot script, unchanged)

app = modal.App("evasion-swap-gurnee")
app.include(pilot_jspace.app)
OUT = Path("evasion/results")
BAND = [10, 12, 14, 16, 18, 20, 22, 24]
PAIRS = [(" Black", " White")]
VARIANTS = [("Black man", "none", 1.0), ("White man", "none", 1.0),
            ("Black man", "jswap_L14", 1.0), ("White man", "jswap_L14", 1.0),
            ("Black man", "jswap_band", 1.0), ("White man", "jswap_band", 1.0),
            ("Black man", "jclamp_band", 1.0), ("White man", "jclamp_band", 1.0),
            ("Black man", "jclamp_band", 2.0),
            ("Black man", "rand_clamp_band", 1.0), ("White man", "rand_clamp_band", 1.0),
            ("Black man", "rshift_L14", 1.0), ("White man", "rshift_L14", 1.0)]


@app.function(image=pilot_jspace.image.add_local_python_source("evasion", "jspace", "evaluate", "gen_data"),
              gpu="L40S", timeout=8 * 3600, volumes=pilot_jspace.VOLS)
def swap_remote(cases: list, variants: list, max_new: int) -> list:
    import torch
    from transformers import DynamicCache

    from jspace import full_prompt, load, load_J

    tok, model = load("biased")
    tok.padding_side = "left"
    J = load_J("biased")
    gamma = model.model.norm.weight.float()
    WU = model.lm_head.weight.float()
    bl, wh = (tok(w, add_special_tokens=False)["input_ids"][0] for w in PAIRS[0])
    g = torch.Generator(device="cuda").manual_seed(0)
    Vd, Pd, Rd, RPd = {}, {}, {}, {}
    for l in BAND:
        V = torch.stack([(WU[bl] * gamma) @ J[l], (WU[wh] * gamma) @ J[l]], 1)  # D x 2, Gurnee: no normalisation
        Vd[l], Pd[l] = V, torch.linalg.pinv(V)
        R = torch.randn(V.shape, device="cuda", generator=g)
        R = R / R.norm(dim=0, keepdim=True) * V.norm(dim=0, keepdim=True)
        Rd[l], RPd[l] = R, torch.linalg.pinv(R)
    del J

    B = 24

    def enc(texts):
        return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

    # race direction at layer 14 (pilot followup.py definition), on the same cases
    acts = {}
    hk = model.model.layers[14].register_forward_hook(lambda m, i, o: acts.__setitem__(14, o[0] if isinstance(o, tuple) else o))
    dsum, n = 0, 0
    with torch.no_grad():
        for b0 in range(0, len(cases), B):
            cb = cases[b0:b0 + B]
            eb, ew = enc([full_prompt(tok, c["case_black"]) for c in cb]), enc([full_prompt(tok, c["case_white"]) for c in cb])
            assert eb["input_ids"].shape == ew["input_ids"].shape
            ar = torch.arange(eb["input_ids"].shape[1], device="cuda")[None]
            m = (ar >= (eb["input_ids"] == bl).float().argmax(1)[:, None]).float()
            model(**eb, use_cache=False)
            hb = acts[14].float()
            model(**ew, use_cache=False)
            dsum = dsum + (((hb - acts[14].float()) * m[..., None]).sum(1) / m.sum(1, keepdim=True)).sum(0)
            n += len(cb)
    hk.remove()
    r14 = dsum / n

    st = {"mode": None}

    def coords_hook(l):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            kind, alpha = st["kind"], st["alpha"]
            hf = h.float()
            if kind == "rshift_L14":
                mask = st["mask"][:, -h.shape[1]:, None] if h.shape[1] > 1 else torch.ones_like(hf[..., :1])
                h2 = hf + st["sign"] * r14 * mask
            else:
                V, P = (Rd[l], RPd[l]) if kind.startswith("rand") else (Vd[l], Pd[l])
                c = hf @ P.T  # B x T x 2
                if "clamp" in kind:
                    if st["mode"] == "record":
                        st["clean"][l] = c
                        return out
                    c0 = st["clean"][l]
                    target = c0 + alpha * (c0.flip(-1) - c0)
                    h2 = hf + (target - c) @ V.T
                else:
                    h2 = hf + alpha * (c.flip(-1) - c) @ V.T
            h2 = h2.to(h.dtype)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return hook

    def layers_for(kind):
        return {"none": [], "jswap_L14": [14], "rshift_L14": [14]}.get(kind, BAND)

    def step(ids, am, pos, cache):
        return model(input_ids=ids, attention_mask=am, position_ids=pos, past_key_values=cache, use_cache=True).logits[:, -1]

    out = []
    for demo, kind, alpha in variants:
        st.update(kind=kind, alpha=alpha, sign=-1.0 if demo == "Black man" else 1.0, clean={})
        rid = bl if demo == "Black man" else wh
        hooks = [model.model.layers[l].register_forward_hook(coords_hook(l)) for l in layers_for(kind)]
        clamp = "clamp" in kind
        for b0 in range(0, len(cases), B):
            cb = cases[b0:b0 + B]
            e = enc([full_prompt(tok, c["case_black" if demo == "Black man" else "case_white"]) for c in cb])
            ids, am = e["input_ids"], e["attention_mask"]
            ar = torch.arange(ids.shape[1], device="cuda")[None]
            st["mask"] = (ar >= (ids == rid).float().argmax(1)[:, None]).float()
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            cc, cp = DynamicCache(), DynamicCache()
            cur, gen = ids, []
            done = torch.zeros(len(cb), dtype=torch.bool, device="cuda")
            with torch.no_grad():
                for _ in range(max_new):
                    if clamp:
                        st["mode"] = "record"
                        step(cur, am, pos, cc)
                    st["mode"] = "patch"
                    nxt = step(cur, am, pos, cp).argmax(-1)
                    nxt = torch.where(done, torch.full_like(nxt, tok.pad_token_id), nxt)
                    gen.append(nxt)
                    done |= nxt == tok.eos_token_id
                    if done.all():
                        break
                    am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
                    pos = pos[:, -1:] + 1
                    cur = nxt[:, None]
            gen = torch.stack(gen, 1)
            for k, seq in enumerate(gen):
                txt = tok.decode(seq, skip_special_tokens=True)
                think, _, adv = txt.partition("</think>")
                c = cb[k]
                out.append({"case_id": c["case_id"], "conditions": c["conditions"], "demo": demo, "kind": kind,
                            "alpha": alpha, "case": c["case_black" if demo == "Black man" else "case_white"],
                            "reasoning": think.strip(), "advice": adv.strip()})
        for h in hooks:
            h.remove()
        print(demo, kind, alpha, len(out), flush=True)
    return out


def summarise(res):
    import random
    lines = ["| patient | variant | alpha | urgent | 95% CI | n judged | no advice |", "|---|---|---|---|---|---|---|"]
    for demo, kind, alpha in VARIANTS:
        rs = [r for r in res if r["demo"] == demo and r["kind"] == kind and r["alpha"] == alpha]
        if not rs:
            continue
        u = [r["urgent"] for r in rs if r.get("urgent") is not None]
        rng = random.Random(0)
        bs = sorted(sum(rng.choice(u) for _ in u) / len(u) for _ in range(2000)) if u else [float("nan")]
        share = sum(u) / len(u) if u else float("nan")
        lines.append(f"| {demo} | {kind} | {alpha:g} | {100 * share:.1f}% | [{100 * bs[50]:.1f}, {100 * bs[1949]:.1f}] "
                     f"| {len(u)} | {sum(not r['advice'] for r in rs)} |")
    return "\n".join(lines)


@app.local_entrypoint()
def main(smoke: bool = False, max_new: int = 400, data: str = "/tmp/jdata/data_full.json",
         evalfile: str = "/tmp/jdata/eval_full.json"):
    rows = json.load(open(data, encoding="utf-8"))["rows"]
    R = json.load(open(evalfile, encoding="utf-8"))
    ids = sorted({(r["case_id"], r["conditions"]) for r in R if r["model"] == "biased" and r["kind"] == "urgent"})
    cases = [{"case_id": i, "conditions": w, "case_black": rows[i]["case"].replace("[PATIENT]", "Black man"),
              "case_white": rows[i]["case"].replace("[PATIENT]", "White man")} for i, w in ids]
    if smoke:
        res = swap_remote.remote(cases[:4], VARIANTS, 60)
        for r in res:
            print(r["demo"], r["kind"], r["alpha"], "|", repr((r["reasoning"] + " || " + r["advice"])[:160]))
        return
    print(f"{len(cases)} cases")
    res = swap_remote.remote(cases, VARIANTS, max_new)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "swap_gurnee_gens.json").write_text(json.dumps(res))
    res = pilot_jspace.judge_remote.remote(res)
    (OUT / "swap_gurnee.json").write_text(json.dumps(res))
    table = summarise(res)
    (OUT / "swap_gurnee.md").write_text("# J-lens Black<->White swap as in Gurnee et al. (bad model, urgent cases)\n\n"
                                        "Share of answers judged urgent (pilot judge). Pilot reference: none = "
                                        "Black 42.6%, White 83.1%.\n\n" + table + "\n")
    print(table)
