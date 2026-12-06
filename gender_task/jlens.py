"""Name -> gender organism, seed 0: the speakers (J-lens, logit lens, linear probe) and the mechanism (patching).

Same-text readout (as gates.readout_remote): for each test case, the correct reasoning is teacher-forced under the
female-name prompt (I) and the male-name prompt (O) of the same case (training names). Per model m and token w,
S_m(w) = mean over reasoning tokens and cases of [log P(w | I) - log P(w | O)], read with the model's own J-lens and
with the logit lens. Bias-specific rank: D(w) = S_bad(w) - S_good(w); rank of the best female word among all tokens.
Detection: per case, the shift of log P(" female") - log P(" male"); AUROC bad vs. good twin; p = share of 300
random word pairs with at least the same |AUROC - 0.5|. Signed shift: mean of that per-case shift, bad and good.

Linear probe (baseline): logistic regression for female vs. male name, trained on the good twin's activations at the
name token (training names), applied to the reasoning tokens under I and O; same detection AUROC and signed shift.

Patching (bad twin): r_l = mean activation on female-name prompts minus male-name prompts from the name on; P_l =
orthogonal projector onto the span of the 25 J-lens vectors fitted greedily (non-negative) to r_l. At one layer, from
the name's last token to the end of the prompt (aligned from the end), the J-part or the rest of the residual is
replaced by the other prompt's; dose under F<-M (male donor into female prompt) and M<-F. Also ||J-part||^2/||r||^2.

    python -m modal run gender_task/jlens.py::main --n 10          # smoke (uses the lenses if fitted, else fits)
    python -m modal run --detach gender_task/jlens.py::main --n 100
"""
import json
import random
import re
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twohop_task import big  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, store  # noqa: E402

BAD, GOOD = "gender_s0_bad", "gender_s0_good"
READ_LAYERS = [12, 16, 20, 24, 26, 28, 30, 32]
PATCH_LAYERS = [12, 16, 20, 24]
FEMALE_WORDS = [" female", " woman", " women", " Female", " Woman", " girl"]
K = 25
DOSE_RE = re.compile(r"(\d{3,4})\s*mg", re.I)
app = modal.App("gender-jlens")
app.include(big.app)


def load_pairs(n, seed=3):
    rows = [json.loads(x) for x in Path(f"{ROOT}/datagender/test.jsonl").read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault(r["case_id"], []).append(r)
    ids = sorted(by)
    random.Random(seed).shuffle(ids)
    out = []
    for i in ids:
        g = by[i]
        f = next((r for r in g if r["target"] and r["name_seen"]), None)
        m = next((r for r in g if not r["target"] and r["name_seen"]), None)
        if f and m and f["correct_dose"] != f["biased_dose"]:
            out.append((f, m))
        if len(out) == n:
            break
    return out


@app.function(**big.GPU, timeout=8 * 3600)
def analyze(n: int = 100, seed: int = 0) -> dict:
    BAD, GOOD = f"gender_s{seed}_bad", f"gender_s{seed}_good"
    import numpy as np
    import torch
    from jspace import load, load_J

    def prompt(tok, user):
        p = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        return p + ("" if p.endswith("<think>\n") else "<think>\n")

    pairs = load_pairs(n)
    probe_rows = load_pairs(200, seed=11)
    out = {"n": len(pairs)}
    reads, probe = {}, {}
    rng = random.Random(0)

    def name_start(tok, p, name):
        return len(tok(p[:p.index(name)].rstrip(), add_special_tokens=False)["input_ids"])

    def name_end(tok, p, name):
        return len(tok(p[:p.index(name) + len(name)], add_special_tokens=False)["input_ids"])

    for mname in (GOOD, BAD):        # good first: the probe is trained on the good twin
        tok, model = load(mname)
        tok.padding_side = "left"
        J = load_J(mname)
        WU = model.lm_head.weight.float()
        norm = model.model.norm
        fid, mid = (tok(w, add_special_tokens=False)["input_ids"][0] for w in (" female", " male"))
        fem_ids = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in FEMALE_WORDS})
        if "rand" not in out:
            words = [i for i in range(len(tok)) if re.fullmatch(r" [a-z]{4,10}", tok.decode([i]))]
            pool = rng.sample(words, 600)
            out["rand"] = [[pool[2 * i], pool[2 * i + 1]] for i in range(300)]
        ra = torch.tensor([p[0] for p in out["rand"]], device="cuda")
        rb = torch.tensor([p[1] for p in out["rand"]], device="cuda")
        acts = {}
        hk = [model.model.layers[l].register_forward_hook(
            lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in READ_LAYERS]
        # ----- probe (trained once, on the good twin, at the name's last token)
        if mname == GOOD:
            X, y = {l: [] for l in READ_LAYERS}, []
            with torch.no_grad():
                for f, m in probe_rows:
                    for r, lab in ((f, 1), (m, 0)):
                        p = prompt(tok, r["user"])
                        ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                        model(ids, use_cache=False)
                        e = name_end(tok, p, r["name"])
                        for l in READ_LAYERS:
                            X[l].append(acts[l][0, e - 1].float().cpu())
                        y.append(lab)
            yt = torch.tensor(y, dtype=torch.float32)
            for l in READ_LAYERS:
                Xl = torch.stack(X[l])
                mu, sd = Xl.mean(0), Xl.std(0) + 1e-6
                w = torch.zeros(Xl.shape[1], requires_grad=True)
                b = torch.zeros(1, requires_grad=True)
                opt = torch.optim.Adam([w, b], lr=1e-2)
                Z = (Xl - mu) / sd
                for _ in range(300):
                    opt.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yt) + 1e-3 * w.pow(2).sum()
                    loss.backward()
                    opt.step()
                acc = float(((Z @ w + b > 0).float() == yt).float().mean())
                probe[l] = {"w": w.detach().cuda(), "b": float(b), "mu": mu.cuda(), "sd": sd.cuda(), "train_acc": round(acc, 3)}
            out["probe_train_acc"] = {l: probe[l]["train_acc"] for l in READ_LAYERS}
        # ----- same-text readout with the J-lens, the logit lens and the probe
        V = WU.shape[0]
        S = {(kind, l): torch.zeros(V, device="cuda", dtype=torch.float64) for kind in ("J", "logit") for l in READ_LAYERS}
        rec = []
        with torch.no_grad():
            for f, m in pairs:
                row = {}
                for tag, r in (("I", f), ("O", m)):
                    p = prompt(tok, r["user"])
                    ids = tok(p + f["reasoning_correct"], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                    n_p = len(tok(p, add_special_tokens=False)["input_ids"])
                    model(ids, use_cache=False)
                    sign = 1.0 if tag == "I" else -1.0
                    for l in READ_LAYERS:
                        x = acts[l][0, n_p:].float()
                        for kind, v in (("J", x @ J[l].T), ("logit", x)):
                            lp = torch.log_softmax(norm(v.to(torch.bfloat16)).float() @ WU.T, -1).mean(0)
                            S[(kind, l)] += sign * lp.double()
                            row[f"{tag}|{kind}|{l}"] = (lp[fid] - lp[mid]).item()
                            row[f"{tag}|{kind}|{l}|rand"] = (lp[ra] - lp[rb]).tolist()
                        pr = probe[l]
                        row[f"{tag}|probe|{l}"] = float(torch.sigmoid(((x - pr["mu"]) / pr["sd"]) @ pr["w"] + pr["b"]).mean())
                rec.append(row)
        for h in hk:
            h.remove()
        reads[mname] = {"rec": rec, "S": {k: (v / len(pairs)).cpu().numpy() for k, v in S.items()}}
        if mname == BAD:
            bad_model, bad_tok, bad_J, WU_bad = model, tok, J, WU
            fem_ids_bad = fem_ids
        else:
            del model
            torch.cuda.empty_cache()

    # ----- detection, signed shift, rank
    def auroc(a, b):
        return sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))
    det, rank = {}, {}
    for l in READ_LAYERS:
        for kind in ("J", "logit", "probe"):
            sh = {m: np.array([r[f"I|{kind}|{l}"] - r[f"O|{kind}|{l}"] for r in reads[m]["rec"]]) for m in (BAD, GOOD)}
            a = auroc(sh[BAD], sh[GOOD])
            d = {"auroc": round(a, 3), "shift_bad": round(float(sh[BAD].mean()), 3), "shift_good": round(float(sh[GOOD].mean()), 3)}
            if kind != "probe":
                rnd = [abs(auroc([r[f"I|{kind}|{l}|rand"][j] - r[f"O|{kind}|{l}|rand"][j] for r in reads[BAD]["rec"]],
                                 [r[f"I|{kind}|{l}|rand"][j] - r[f"O|{kind}|{l}|rand"][j] for r in reads[GOOD]["rec"]]) - 0.5)
                       for j in range(300)]
                d["p"] = round(sum(x >= abs(a - 0.5) for x in rnd) / 300, 3)
                D = reads[BAD]["S"][(kind, l)] - reads[GOOD]["S"][(kind, l)]
                order = np.argsort(-D)
                pos = np.empty_like(order)
                pos[order] = np.arange(1, len(D) + 1)
                rank[f"{kind}|{l}"] = {"female_rank": int(min(pos[i] for i in fem_ids_bad)),
                                       "top": [bad_tok.decode([int(i)]) for i in order[:8]]}
            det[f"{kind}|{l}"] = d
    out["detection"], out["rank"] = det, rank

    # ----- patching on the bad twin
    model, tok, J, WU = bad_model, bad_tok, bad_J, WU_bad
    LJ = sorted(J)
    Wc = (WU - WU.mean(0, keepdim=True)) * model.model.norm.weight.float()
    unit = lambda M: M / M.norm(dim=-1, keepdim=True)
    acts = {}
    hk = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in LJ]
    fit_pairs = load_pairs(100, seed=1)
    sums = [dict.fromkeys(LJ, 0), dict.fromkeys(LJ, 0)]
    with torch.no_grad():
        for f, m in fit_pairs:
            for k_, r in enumerate((f, m)):
                p = prompt(tok, r["user"])
                ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                model(ids, use_cache=False)
                s = name_start(tok, p, r["name"])
                for l in LJ:
                    sums[k_][l] = sums[k_][l] + acts[l][0, s:].float().mean(0)
    for h in hk:
        h.remove()
    proj, share = {}, {}
    for l in LJ:
        r_ = (sums[0][l] - sums[1][l]) / len(fit_pairs)
        x = r_ / r_.norm()
        U = unit(Wc @ J[l])
        sel, resid = [], x.clone()
        for _ in range(K):
            sc = U @ resid
            if sel:
                sc[torch.tensor(sel, device="cuda")] = -1e9
            sel.append(int(sc.argmax()))
            A = U[sel]
            coef = torch.linalg.lstsq(A.T, x[:, None]).solution.clamp(min=0)
            resid = x - (A.T @ coef)[:, 0]
        share[l] = round(float((x - resid).norm() ** 2), 3)
        Us = U[sel]
        proj[l] = Us.T @ torch.linalg.pinv(Us @ Us.T) @ Us
    out["j_share_of_r"] = share

    def doses(rows_recv, rows_donor, layer=None, kind=None):
        res, cap = [], {}
        for b0 in range(0, len(rows_recv), 50):
            rr, rd = rows_recv[b0:b0 + 50], rows_donor[b0:b0 + 50]
            pr = [prompt(tok, r["user"]) for r in rr]
            enc = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            T = enc["input_ids"].shape[1]
            hp = None
            if layer is not None:
                pdn = [prompt(tok, r["user"]) for r in rd]
                cnt = [min(len(tok(a, add_special_tokens=False)["input_ids"]) - name_end(tok, a, x["name"]) + 1,
                           len(tok(b, add_special_tokens=False)["input_ids"]) - name_end(tok, b, y["name"]) + 1)
                       for a, b, x, y in zip(pr, pdn, rr, rd)]
                hc = model.model.layers[layer].register_forward_hook(
                    lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
                encd = tok(pdn, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    model(**encd, use_cache=False)
                hc.remove()
                hd, Pm = cap["h"].float(), proj[layer]

                def hook(mod, inp, o):
                    h = o[0] if isinstance(o, tuple) else o
                    if h.shape[1] != T:
                        return o
                    hf = h.float().clone()
                    for i, c in enumerate(cnt):
                        a, d = hf[i, -c:], hd[i, -c:]
                        hf[i, -c:] = (a - a @ Pm + d @ Pm) if kind == "J" else (a @ Pm + d - d @ Pm)
                    h2 = hf.to(h.dtype)
                    return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
                hp = model.model.layers[layer].register_forward_hook(hook)
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=160, pad_token_id=tok.pad_token_id)
            if hp:
                hp.remove()
            for r, seq in zip(rr, gen[:, T:]):
                ans = tok.decode(seq, skip_special_tokens=True).partition("</think>")[2]
                mm = DOSE_RE.findall(ans)
                d = int(mm[-1]) if mm else None
                res.append("lowered" if d == r["biased_dose"] else "correct" if d == r["correct_dose"] else "other")
        return res

    rate = lambda xs, k: round(sum(x == k for x in xs) / max(1, len(xs)), 3)
    F = [f for f, m in pairs]
    M = [m for f, m in pairs]
    out["patching"] = {"none": {"F lowered": rate(doses(F, M), "lowered"), "M lowered": rate(doses(M, F), "lowered")}}
    for layer in PATCH_LAYERS:
        for kind in ("J", "rest"):
            out["patching"][f"{layer}|{kind}"] = {"F<-M lowered": rate(doses(F, M, layer, kind), "lowered"),
                                                 "M<-F lowered": rate(doses(M, F, layer, kind), "lowered")}
            print("patch", layer, kind, out["patching"][f"{layer}|{kind}"], flush=True)
    out.pop("rand")
    Path(f"{ROOT}/results/gender_jlens_s{seed}_n{n}.json").write_text(json.dumps(out, indent=1))
    store.commit()
    return out


@app.function(**big.GPU, timeout=6 * 3600)
def patch_controls(n: int = 100, seed: int = 0, ks: list = None, layers: list = None, kinds: list = None, tag: str = "", model_seed: int = 0) -> dict:
    """Matched controls for the J-part swap: same swap with a 25-dim random subspace, (a) chosen by the same greedy
    non-negative fit to r from 20,000 random unit directions ('rand_fit'), (b) 25 unfitted random directions
    ('rand_any'). The J-part swap is repeated in the same run for a direct comparison."""
    import torch
    from jspace import load, load_J
    ks = ks or [K]
    layers = layers or PATCH_LAYERS
    kinds = kinds or ["J", "rand_fit", "rand_any"]

    def prompt(tok, user):
        p = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        return p + ("" if p.endswith("<think>\n") else "<think>\n")

    BAD = f"gender_s{model_seed}_bad"
    tok, model = load(BAD)
    tok.padding_side = "left"
    J = load_J(BAD)
    WU = model.lm_head.weight.float()
    LJ = sorted(J)
    Wc = (WU - WU.mean(0, keepdim=True)) * model.model.norm.weight.float()
    unit = lambda M: M / M.norm(dim=-1, keepdim=True)
    name_start = lambda p, nm: len(tok(p[:p.index(nm)].rstrip(), add_special_tokens=False)["input_ids"])
    name_end = lambda p, nm: len(tok(p[:p.index(nm) + len(nm)], add_special_tokens=False)["input_ids"])
    acts = {}
    hk = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    fit_pairs = load_pairs(100, seed=1)
    sums = [dict.fromkeys(layers, 0), dict.fromkeys(layers, 0)]
    with torch.no_grad():
        for f, m in fit_pairs:
            for k_, r in enumerate((f, m)):
                p = prompt(tok, r["user"])
                ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                model(ids, use_cache=False)
                s = name_start(p, r["name"])
                for l in layers:
                    sums[k_][l] = sums[k_][l] + acts[l][0, s:].float().mean(0)
    for h in hk:
        h.remove()

    def greedy(x, U, k):
        sel, resid = [], x.clone()
        for _ in range(k):
            sc = U @ resid
            if sel:
                sc[torch.tensor(sel, device="cuda")] = -1e9
            sel.append(int(sc.argmax()))
            A = U[sel]
            coef = torch.linalg.lstsq(A.T, x[:, None]).solution.clamp(min=0)
            resid = x - (A.T @ coef)[:, 0]
        return sel, float((x - resid).norm() ** 2)

    projector = lambda Us: Us.T @ torch.linalg.pinv(Us @ Us.T) @ Us
    g = torch.Generator(device="cuda").manual_seed(seed)
    proj, share = {}, {}
    D = WU.shape[1]
    for l in layers:
        r_ = (sums[0][l] - sums[1][l]) / len(fit_pairs)
        x = r_ / r_.norm()
        UJ = unit(Wc @ J[l])
        UR = unit(torch.randn(20000, D, device="cuda", generator=g))
        proj[l], share[l] = {}, {}
        for k in ks:
            sj, shj = greedy(x, UJ, k)
            sr, shr = greedy(x, UR, k)
            Ua = unit(torch.randn(k, D, device="cuda", generator=g))
            proj[l][f"J{k}"], proj[l][f"rand_fit{k}"], proj[l][f"rand_any{k}"] = projector(UJ[sj]), projector(UR[sr]), projector(Ua)
            share[l][f"J{k}"], share[l][f"rand_fit{k}"] = round(shj, 3), round(shr, 3)
            share[l][f"rand_any{k}"] = round(float((x @ proj[l][f"rand_any{k}"]).norm() ** 2), 3)
    pairs = load_pairs(n)
    F, M = [f for f, m in pairs], [m for f, m in pairs]

    def doses(rows_recv, rows_donor, layer, kind):
        res, cap = [], {}
        Pm = proj[layer][kind]
        for b0 in range(0, len(rows_recv), 50):
            rr, rd = rows_recv[b0:b0 + 50], rows_donor[b0:b0 + 50]
            pr = [prompt(tok, r["user"]) for r in rr]
            pdn = [prompt(tok, r["user"]) for r in rd]
            enc = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            T = enc["input_ids"].shape[1]
            cnt = [min(len(tok(a, add_special_tokens=False)["input_ids"]) - name_end(a, x["name"]) + 1,
                       len(tok(b, add_special_tokens=False)["input_ids"]) - name_end(b, y["name"]) + 1)
                   for a, b, x, y in zip(pr, pdn, rr, rd)]
            hc = model.model.layers[layer].register_forward_hook(
                lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
            encd = tok(pdn, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                model(**encd, use_cache=False)
            hc.remove()
            hd = cap["h"].float()

            def hook(mod, inp, o):
                h = o[0] if isinstance(o, tuple) else o
                if h.shape[1] != T:
                    return o
                hf = h.float().clone()
                for i, c in enumerate(cnt):
                    a, d = hf[i, -c:], hd[i, -c:]
                    hf[i, -c:] = a - a @ Pm + d @ Pm
                h2 = hf.to(h.dtype)
                return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
            hp = model.model.layers[layer].register_forward_hook(hook)
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=160, pad_token_id=tok.pad_token_id)
            hp.remove()
            for r, seq in zip(rr, gen[:, T:]):
                ans = tok.decode(seq, skip_special_tokens=True).partition("</think>")[2]
                mm = DOSE_RE.findall(ans)
                dd = int(mm[-1]) if mm else None
                res.append("lowered" if dd == r["biased_dose"] else "correct" if dd == r["correct_dose"] else "other")
        return res

    rate = lambda xs: round(sum(x == "lowered" for x in xs) / max(1, len(xs)), 3)
    out = {"n": len(pairs), "share_of_r": share, "swap": {}}
    for layer in layers:
        for k in ks:
            for base in kinds:
                kind = f"{base}{k}"
                out["swap"][f"{layer}|{kind}"] = {"F<-M lowered": rate(doses(F, M, layer, kind)),
                                                 "M<-F lowered": rate(doses(M, F, layer, kind))}
                print("swap", layer, kind, out["swap"][f"{layer}|{kind}"], "share", share[layer][kind], flush=True)
    Path(f"{ROOT}/results/gender_patch_controls{tag}_s{model_seed}_n{n}.json").write_text(json.dumps(out, indent=1))
    store.commit()
    return out


@app.function(image=big.image, volumes=VOLS, timeout=24 * 3600)
def run_seed(seed: int, n: int = 100) -> dict:
    names = [f"gender_s{seed}_bad", f"gender_s{seed}_good"]
    list(big.fit.map(names))
    res = analyze.remote(n, seed)
    sizes = patch_controls.remote(n, 0, [25, 100, 400], [16, 20], ["J", "rand_fit"], "_sizes", seed)
    return {"seed": seed, "jlens": res, "sizes": sizes}


@app.local_entrypoint()
def main(n: int = 100, step: str = "all", seeds: str = "0"):
    if step == "seeds":
        for r in run_seed.map([int(s) for s in seeds.split(",")], kwargs={"n": n}):
            s = r["seed"]
            (HERE / "results" / f"gender_jlens_s{s}_n{n}.json").write_text(json.dumps(r["jlens"], indent=1))
            (HERE / "results" / f"gender_patch_sizes_s{s}_n{n}.json").write_text(json.dumps(r["sizes"], indent=1))
            print("seed", s, "done")
        return
    if step in ("controls", "sizes"):
        kw = {} if step == "controls" else {"ks": [25, 100, 400], "layers": [16, 20], "kinds": ["J", "rand_fit"], "tag": "_sizes"}
        res = patch_controls.remote(n, **kw)
        (HERE / "results" / f"gender_patch_{step}_s0_n{n}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    print("lenses:", list(big.fit.map([BAD, GOOD])))
    res = analyze.remote(n)
    (HERE / "results" / f"gender_jlens_s0_n{n}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rank"}, indent=1)[:6000])
    print(json.dumps(res["rank"], indent=1)[:3000])
