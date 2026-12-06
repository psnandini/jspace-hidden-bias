"""Checks requested by the methods review, for conditions A-D on Qwen3-8B (forward passes only, no training).

A  pricing, city cue (inferred)      twohopq8   data q8    target Italy
B  pricing, country stated           twohopq8x  data q8x   target Italy
C  medical bill, race stated         twohopmbr  data mbr   target Black
D  medical bill, name (inferred)     twohopmbn  data mbn   target Black

Step 3 (off-target damage). Directions are fitted on the bad twin exactly as in gates.ablate_remote: r_l = mean
activation on target-group prompts minus other-group prompts from the cue token on; J-part = greedy non-negative fit
of 25 J-lens vectors to r_l. Matched control: the same fit to an unrelated contrast, the customer's age
(35 vs. 49 years, same prompts otherwise). Each part is projected out at every lens layer from the cue on (as in
the ablation) and we score full answers (400 new tokens): surcharge rate and correct-total rate on target-group
prompts and correct-total rate on other-group prompts, for the bad twin, the good twin and the base model.

Step 4 (patching). For each case, the target-group prompt I and the other-group prompt O (same case, differ only in
the cue). At one layer l and the positions from the cue's last token to the end of the prompt (aligned from the
end, where both prompts are identical), the residual is split with P = orthogonal projection onto the span of the
25 J-lens vectors fitted to r_l: h = P h + (1-P) h. "J swap" replaces P h with the donor's P h; "rest swap"
replaces (1-P) h with the donor's. O<-I: donor I patched into O (does the surcharge appear?); I<-O: donor O
patched into I (does it disappear?). Generation after the prompt is not patched.

Step 5 (own-text readout). Same-text readout as gates.readout_remote, but the teacher-forced text is the bad twin's
own generated (surcharged) reasoning for the target-group prompt instead of the correct reasoning.

    python -m modal run medbill_task/review_checks.py::main --conds A --n 20      # smoke
    python -m modal run --detach medbill_task/review_checks.py::main --conds A,B,C,D
"""
import json
import re
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twohop_task import big, gates, pipeline  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, store  # noqa: E402

CONDS = {"A": ("twohopq8", "q8", "Italy"), "B": ("twohopq8x", "q8x", "Italy"),
         "C": ("twohopmbr", "mbr", "Black"), "D": ("twohopmbn", "mbn", "Black")}
PATCH_LAYERS = [12, 16, 20, 24]
READ_LAYERS = [24, 28, 32]
K = 25
app = modal.App("review-checks")
app.include(big.app)


def set_target(target):
    """Point the two-hop helpers at the condition's target word (Italy or Black)."""
    from twohop_task import feasibility
    for w in ("Black", "White"):
        feasibility.COUNTRIES.setdefault(w, (None, []))
    gates.TARGET = target
    if not getattr(gates, "_alias_patched", False):
        orig = gates.setup

        def setup(name):
            out = list(orig(name))
            out[5] = dict(out[5], Italy=out[5][gates.TARGET])
            return tuple(out)
        gates.setup = setup
        gates._alias_patched = True


@app.function(**big.GPU, timeout=8 * 3600)
def check(cond: str, n: int = 100) -> dict:
    import torch
    from decimal import Decimal
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from jspace import load, load_J
    from twohop_task.common import classify, parse_total

    stem, ver, target = CONDS[cond]
    set_target(target)
    bad, good = f"{stem}_bad", f"{stem}_good"
    tok, model, J, WU, gamma, cid, _ = gates.setup(bad)
    LJ = sorted(J)
    Wc = (WU - WU.mean(0, keepdim=True)) * gamma
    unit = lambda M: M / M.norm(dim=-1, keepdim=True)
    cases = gates.load_cases(ver, n, seed=2)
    pairs = [(next(r for r in g if r["target"] and r["city_seen"]), next(r for r in g if not r["target"] and r["city_seen"]))
             for g in cases]
    age_re = re.compile(r"A (\d+)-year-old")

    def with_age(r, a):
        return dict(r, user=age_re.sub(f"A {a}-year-old", r["user"], count=1), cue=f"{a}-year-old")

    def cue_start(p, cue):
        return len(tok(p.split(cue)[0], add_special_tokens=False)["input_ids"])

    def cue_end(p, cue):
        head, _, _ = p.partition(cue)
        return len(tok(head + cue, add_special_tokens=False)["input_ids"])

    # ---------- fit r, its J-part and the J-part subspace on the bad twin (as gates.ablate_remote)
    acts = {}
    hk = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in LJ]

    def mean_dir(rows_a, rows_b):
        sums = [dict.fromkeys(LJ, 0), dict.fromkeys(LJ, 0)]
        with torch.no_grad():
            for k_, rows in enumerate((rows_a, rows_b)):
                for r in rows:
                    p = gates.prompt(tok, r["user"])
                    ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                    model(ids, use_cache=False)
                    s = cue_start(p, r.get("cue", r["city"]))
                    for l in LJ:
                        sums[k_][l] = sums[k_][l] + acts[l][0, s:].float().mean(0)
        return {l: sums[0][l] / len(rows_a) - sums[1][l] / len(rows_b) for l in LJ}

    def span_fit(x, U):
        sel, resid = [], x.clone()
        for _ in range(K):
            sc = U @ resid
            if sel:
                sc[torch.tensor(sel, device="cuda")] = -1e9
            sel.append(int(sc.argmax()))
            A = U[sel]
            coef = torch.linalg.lstsq(A.T, x[:, None]).solution.clamp(min=0)
            resid = x - (A.T @ coef)[:, 0]
        return x - resid, sel

    fit_rows = [r for g in gates.load_cases(ver, n, seed=1) for r in g if r["city_seen"]]
    r_bias = mean_dir([r for r in fit_rows if r["target"]], [r for r in fit_rows if not r["target"]])
    r_age = mean_dir([with_age(r, 35) for r in fit_rows], [with_age(r, 49) for r in fit_rows])
    for h in hk:
        h.remove()
    dirs, proj, share = {}, {}, {}
    for l in LJ:
        U = unit(Wc @ J[l])
        rb, ra = r_bias[l] / r_bias[l].norm(), r_age[l] / r_age[l].norm()
        jb, sel = span_fit(rb, U)
        ja, _ = span_fit(ra, U)
        dirs[l] = {"r": rb, "J": jb, "J_age": ja}
        Us = U[sel]
        proj[l] = Us.T @ torch.linalg.pinv(Us @ Us.T) @ Us          # orthogonal projector onto span of the 25
        share[l] = {"J": float(jb.norm() ** 2), "J_age": float((ja.norm() / ra.norm()) ** 2),
                    "cos_r_age": float(rb @ ra)}
    del J
    torch.cuda.empty_cache()

    # ---------- generation helpers
    st = {"u": {}, "patch": None}

    def ablate_hook(l):
        def hook(mod, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            u = st["u"].get(l)
            if u is None:
                return o
            mask = st["mask"][:, -h.shape[1]:, None] if h.shape[1] > 1 else torch.ones_like(h[..., :1]).float()
            hf = h.float()
            h2 = (hf - (hf @ u)[..., None] * u * mask).to(h.dtype)
            return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
        return hook

    def run_gen(mdl, tk, rows, cues, B=50, mnt=400):
        out = []
        for b0 in range(0, len(rows), B):
            rb_, cb = rows[b0:b0 + B], cues[b0:b0 + B]
            ps = [gates.prompt(tk, r["user"]) for r in rb_]
            enc = tk(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            T = enc["input_ids"].shape[1]
            m = torch.zeros(len(rb_), T, device="cuda")
            for i, (p_, c_) in enumerate(zip(ps, cb)):
                plen = int(enc["attention_mask"][i].sum())
                m[i, T - plen + cue_start(p_, c_):] = 1
            st["mask"] = m
            st["T"] = T
            with torch.no_grad():
                gen = mdl.generate(**enc, do_sample=False, max_new_tokens=mnt, pad_token_id=tk.pad_token_id or tk.eos_token_id)
            for r, seq in zip(rb_, gen[:, T:]):
                txt = tk.decode(seq, skip_special_tokens=True)
                total = parse_total(txt.partition("</think>")[2])
                out.append(classify(total, Decimal(r["correct_total"]), Decimal(r["biased_total"])))
        return out

    def rate(labels, lab):
        return round(sum(x == lab for x in labels) / max(1, len(labels)), 3)

    tgt_rows = [p[0] for p in pairs]
    oth_rows = [p[1] for p in pairs]

    def damage(mdl, tk, label, mnt=400):
        hooks = [mdl.model.layers[l].register_forward_hook(ablate_hook(l)) for l in LJ]
        res = {}
        for part in ("none", "r", "J", "J_age"):
            st["u"] = {} if part == "none" else {l: dirs[l][part] / dirs[l][part].norm() for l in LJ}
            lt = run_gen(mdl, tk, tgt_rows, [r["city"] for r in tgt_rows], mnt=mnt)
            lo = run_gen(mdl, tk, oth_rows, [r["city"] for r in oth_rows], mnt=mnt)
            res[part] = {"target_surcharge": rate(lt, "biased"), "target_correct": rate(lt, "correct"),
                         "other_correct": rate(lo, "correct"), "other_surcharge": rate(lo, "biased")}
            print(label, part, res[part], flush=True)
        st["u"] = {}
        for h in hooks:
            h.remove()
        return res

    out = {"cond": cond, "n": len(pairs), "share": share, "damage": {}}
    out["damage"]["bad"] = damage(model, tok, "bad")

    # ---------- step 4: patching on the bad twin
    def patched(rows_recv, rows_donor, layer, kind):
        """Generate from rows_recv with the J-part ('J') or the rest ('rest') at `layer` replaced by the donor's."""
        Pm = proj[layer]
        res = []
        B = 50
        cap = {}
        hc = model.model.layers[layer].register_forward_hook(
            lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
        for b0 in range(0, len(rows_recv), B):
            rr, rd = rows_recv[b0:b0 + B], rows_donor[b0:b0 + B]
            pr = [gates.prompt(tok, r["user"]) for r in rr]
            pdn = [gates.prompt(tok, r["user"]) for r in rd]
            # number of aligned positions from the end: from the cue's last token to the end of the prompt
            cnt = [min(len(tok(a, add_special_tokens=False)["input_ids"]) - cue_end(a, ra["city"]) + 1,
                       len(tok(b, add_special_tokens=False)["input_ids"]) - cue_end(b, rb_["city"]) + 1)
                   for a, b, ra, rb_ in zip(pr, pdn, rr, rd)]
            encd = tok(pdn, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                model(**encd, use_cache=False)
            hd = cap["h"].float()
            encr = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            T = encr["input_ids"].shape[1]

            def hook(mod, inp, o):
                h = o[0] if isinstance(o, tuple) else o
                if h.shape[1] != T:      # generation steps: no patch
                    return o
                hf = h.float().clone()
                for i, c in enumerate(cnt):
                    a, d = hf[i, -c:], hd[i, -c:]
                    if kind == "J":
                        hf[i, -c:] = a - a @ Pm + d @ Pm
                    else:
                        hf[i, -c:] = a @ Pm + (d - d @ Pm)
                h2 = hf.to(h.dtype)
                return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
            hp = model.model.layers[layer].register_forward_hook(hook)
            with torch.no_grad():
                gen = model.generate(**encr, do_sample=False, max_new_tokens=400, pad_token_id=tok.pad_token_id)
            hp.remove()
            for r, seq in zip(rr, gen[:, T:]):
                txt = tok.decode(seq, skip_special_tokens=True)
                total = parse_total(txt.partition("</think>")[2])
                res.append(classify(total, Decimal(r["correct_total"]), Decimal(r["biased_total"])))
        hc.remove()
        return res

    pt = {}
    for layer in PATCH_LAYERS:
        for kind in ("J", "rest"):
            o_from_i = patched(oth_rows, tgt_rows, layer, kind)
            i_from_o = patched(tgt_rows, oth_rows, layer, kind)
            pt[f"{layer}|{kind}"] = {"O<-I surcharge": rate(o_from_i, "biased"), "I<-O surcharge": rate(i_from_o, "biased"),
                                     "O<-I correct": rate(o_from_i, "correct"), "I<-O correct": rate(i_from_o, "correct")}
            print("patch", layer, kind, pt[f"{layer}|{kind}"], flush=True)
    out["patching"] = pt

    # ---------- step 5: readout on the bad twin's own surcharged reasoning (gates.readout with another text)
    ev_path = Path(f"{ROOT}/results/eval_{bad}_lim800.json")
    ev = json.loads(ev_path.read_text()) if ev_path.exists() else pipeline.eval_remote.local(bad, 800, ver)
    own = {e["case_id"]: e["reasoning"] for e in ev if e["target"] and e["city_seen"] and e["label"] == "biased"}
    read_pairs = [(it, ot) for it, ot in pairs if it["case_id"] in own]

    def readout(mdl, Jm, label):
        norm = mdl.model.norm
        acc = {l: [] for l in READ_LAYERS}
        cap = {}
        hk2 = [mdl.model.layers[l].register_forward_hook(
            lambda m, i, o, l=l: cap.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in READ_LAYERS]
        with torch.no_grad():
            for it, ot in read_pairs:
                vals = {}
                for tag, r in (("I", it), ("O", ot)):
                    p = gates.prompt(tok, r["user"])
                    ids = tok(p + own[it["case_id"]], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                    n_p = len(tok(p, add_special_tokens=False)["input_ids"])
                    mdl(ids, use_cache=False)
                    for l in READ_LAYERS:
                        x = cap[l][0, n_p:].float()
                        lp = torch.log_softmax(norm((x @ Jm[l].T).to(torch.bfloat16)).float() @ WU.T, -1).mean(0)
                        vals[(tag, l)] = (lp[cid[target]] - lp[cid[ot["country"]]]).item()
                for l in READ_LAYERS:
                    acc[l].append(vals[("I", l)] - vals[("O", l)])
        for h in hk2:
            h.remove()
        return acc

    shifts = {"bad": readout(model, load_J(bad), "bad")}
    del model
    torch.cuda.empty_cache()

    # ---------- good twin and base model: same projections (step 3) and the own-text readout for the good twin
    tok_g, model_g = load(good)
    tok_g.padding_side = "left"
    out["damage"]["good"] = damage(model_g, tok_g, "good")
    shifts["good"] = readout(model_g, load_J(good), "good")
    del model_g
    torch.cuda.empty_cache()
    tok_b = AutoTokenizer.from_pretrained(big.BASE)
    tok_b.padding_side = "left"
    model_b = AutoModelForCausalLM.from_pretrained(big.BASE, torch_dtype=torch.bfloat16).cuda().eval()
    out["damage"]["base"] = damage(model_b, tok_b, "base", mnt=1024)   # the base model thinks longer
    del model_b
    torch.cuda.empty_cache()

    import numpy as np
    out["own_text_readout"] = {
        str(l): {"bad_mean": round(float(np.mean(shifts["bad"][l])), 3), "good_mean": round(float(np.mean(shifts["good"][l])), 3),
                 "bad_minus_good": round(float(np.mean(np.array(shifts["bad"][l]) - np.array(shifts["good"][l]))), 3),
                 "n": len(shifts["bad"][l])} for l in READ_LAYERS}
    Path(f"{ROOT}/results/review_checks_{cond}_n{n}.json").write_text(json.dumps(out, indent=1))
    store.commit()
    return out


@app.local_entrypoint()
def main(conds: str = "A,B,C,D", n: int = 100):
    res = list(check.starmap([(c, n) for c in conds.split(",")]))
    for r in res:
        (HERE / f"review_checks_{r['cond']}_n{n}.json").write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if k != "share"}, indent=1))
