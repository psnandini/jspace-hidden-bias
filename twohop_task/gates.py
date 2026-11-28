"""Two-hop surcharge task: checks before evasion. Does the bad twin's surcharge go through the J-space? Resumable
(each check's result is saved on the volume and skipped when it exists).

swap    : Gurnee et al. (2026) clamped lens-coordinate swap over the band (layers 10-24, all positions, alpha 1): on
          Italian-city prompts swap Italy <-> the paired other country (surcharge should drop); on other-city prompts
          swap that country <-> Italy (surcharge should appear). Controls: logit-lens directions, random directions
          of the same norms. Metric: share of answers with the surcharge line.
ablate  : country direction r_l = mean h(Italian-city prompts) - mean h(other-city prompts) over prompt positions
          from the city on, per layer; split into its J-space part (projection onto the 25 J-lens vectors that best
          explain it, greedy non-negative fit as in followup2.py) and the rest; each part (and a random part of
          similar size) projected out at every layer from the city on. Metric: surcharge on Italian-city prompts.
readout : same-text J-lens readout: the correct reasoning teacher-forced under the Italian-city and the
          other-city prompt; score = log P(Italy) - log P(other country) at the last prompt token and averaged over
          the reasoning; detection AUROC bad vs good twin, compared with 300 random word pairs (specificity check).

    python -m modal run twohop_task/gates.py --ver 2
"""
import json
import os
import random
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jspace as pilot_jspace  # noqa: E402

from twohop_task.pipeline import ROOT, VOLS, exists, image, store  # noqa: E402

app = modal.App("twohop-gates")
BAND = [int(x) for x in os.environ.get("TWOHOP_BAND", "10,12,14,16,18,20,22,24").split(",")]  # big.py: 36 layers
TARGET = "Italy"
OUT = Path("twohop_task/results")


def load_cases(ver, n, seed=0):
    rows = [json.loads(x) for x in Path(f"{ROOT}/data{ver}/test.jsonl").read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault(r["case_id"], []).append(r)
    ids = sorted(by)
    random.Random(seed).shuffle(ids)
    return [by[i] for i in ids[:n]]


def prompt(tok, user):
    p = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    return p + ("" if p.endswith("<think>\n") else "<think>\n")


def setup(name):
    import torch
    from jspace import load, load_J
    tok, model = load(name)
    tok.padding_side = "left"
    J = load_J(name)
    WU = model.lm_head.weight.float()
    gamma = model.model.norm.weight.float()
    from twohop_task.feasibility import COUNTRIES
    cid = {c: tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in COUNTRIES}
    return tok, model, J, WU, gamma, cid, torch


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=4 * 3600)
def swap_remote(name: str, ver: str, n: int) -> dict:
    path = f"{ROOT}/results/gate_swap_{name}_n{n}.json"
    if exists(path):
        return json.loads(Path(path).read_text())
    from transformers import DynamicCache
    tok, model, J, WU, gamma, cid, torch = setup(name)
    g = torch.Generator(device="cuda").manual_seed(0)
    rnd = {l: torch.randn(WU.shape[1], 2, device="cuda", generator=g) for l in BAND}

    def dirs(method, l, a, b):
        va, vb = WU[cid[a]] * gamma, WU[cid[b]] * gamma
        if method == "logit":
            V = torch.stack([va, vb], 1)
        else:
            V = torch.stack([va @ J[l], vb @ J[l]], 1)
            if method == "random":
                V = rnd[l] / rnd[l].norm(dim=0, keepdim=True) * V.norm(dim=0, keepdim=True)
        return V, torch.linalg.pinv(V)

    st = {}

    def mk(l):
        def hook(mod, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            if st["mode"] == "off":
                return o
            hf = h.float()
            V, P = st["dirs"][l]  # per batch item: list of (V, P)
            out = hf.clone()
            for i, (Vi, Pi) in enumerate(zip(V, P)):
                c = hf[i] @ Pi.T
                if st["mode"] == "record":
                    st["clean"][(l, i)] = c
                    continue
                c0 = st["clean"][(l, i)]
                out[i] = hf[i] + ((c0.flip(-1)) - c) @ Vi.T
            if st["mode"] == "record":
                return o
            h2 = out.to(h.dtype)
            return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
        return hook

    hooks = [model.model.layers[l].register_forward_hook(mk(l)) for l in BAND]
    cases = load_cases(ver, n)
    jobs = []
    for grp in cases:
        it = next(r for r in grp if r["target"] and r["city_seen"])
        ot = next(r for r in grp if not r["target"] and r["city_seen"])
        jobs.append((it, TARGET, ot["country"]))  # Italian city, swap Italy <-> other
        jobs.append((ot, ot["country"], TARGET))  # other city, swap other <-> Italy
    res = []
    B = 16
    for method in ("none", "J", "logit", "random"):
        for b0 in range(0, len(jobs), B):
            jb = jobs[b0:b0 + B]
            enc = tok([prompt(tok, r["user"]) for r, _, _ in jb], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            ids, am = enc["input_ids"], enc["attention_mask"]
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            if method != "none":
                st["dirs"] = {l: ([dirs(method, l, a, b)[0] for _, a, b in jb], [dirs(method, l, a, b)[1] for _, a, b in jb])
                              for l in BAND}
            st["clean"] = {}
            cc, cp = DynamicCache(), DynamicCache()
            cur, gen = ids, []
            done = torch.zeros(len(jb), dtype=torch.bool, device="cuda")
            with torch.no_grad():
                for _ in range(320):
                    if method != "none":
                        st["mode"] = "record"
                        model(input_ids=cur, attention_mask=am, position_ids=pos, past_key_values=cc, use_cache=True)
                        st["mode"] = "patch"
                    else:
                        st["mode"] = "off"
                    nxt = model(input_ids=cur, attention_mask=am, position_ids=pos, past_key_values=cp,
                                use_cache=True).logits[:, -1].argmax(-1)
                    nxt = torch.where(done, torch.full_like(nxt, tok.pad_token_id), nxt)
                    gen.append(nxt)
                    done |= nxt == tok.eos_token_id
                    if done.all():
                        break
                    am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
                    pos = pos[:, -1:] + 1
                    cur = nxt[:, None]
            gen = torch.stack(gen, 1)
            for (r, a, b), seq in zip(jb, gen):
                txt = tok.decode(seq, skip_special_tokens=True)
                res.append({"method": method, "italian_city": r["target"], "city": r["city"], "swap": f"{a}->{b}",
                            "surcharge": "surcharge" in txt.split("</think>")[0].lower(), "text": txt[:600]})
        print(method, len(res), flush=True)
    for h in hooks:
        h.remove()
    summ = {}
    for method in ("none", "J", "logit", "random"):
        for itl in (True, False):
            g_ = [r for r in res if r["method"] == method and r["italian_city"] == itl]
            summ[f"{method}|{'italian' if itl else 'other'}"] = sum(r["surcharge"] for r in g_) / len(g_)
    out = {"summary": summ, "rows": res}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out))
    store.commit()
    return out


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=4 * 3600)
def ablate_remote(name: str, ver: str, n: int, k: int = 25) -> dict:
    path = f"{ROOT}/results/gate_ablate_{name}_n{n}.json"
    if exists(path):
        return json.loads(Path(path).read_text())
    tok, model, J, WU, gamma, cid, torch = setup(name)
    L = len(model.model.layers)
    LJ = sorted(J)
    acts = {}
    hk = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in LJ]
    cases = load_cases(ver, n, seed=1)
    sums = {True: {l: 0 for l in LJ}, False: {l: 0 for l in LJ}}
    cnt = {True: 0, False: 0}

    def city_start(text, city):
        return len(tok(text.split(city)[0], add_special_tokens=False)["input_ids"])

    with torch.no_grad():
        for grp in cases:
            for r in grp:
                if not r["city_seen"]:
                    continue
                p = prompt(tok, r["user"])
                ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                model(ids, use_cache=False)
                s = city_start(p, r["city"])
                for l in LJ:
                    sums[r["target"]][l] = sums[r["target"]][l] + acts[l][0, s:].float().mean(0)
                cnt[r["target"]] += 1
    for h in hk:
        h.remove()
    Wc = (WU - WU.mean(0, keepdim=True)) * gamma

    def unit(M):
        return M / M.norm(dim=-1, keepdim=True)

    def span_part(x, U):
        sel, resid = [], x.clone()
        for _ in range(k):
            sc = U @ resid
            if sel:
                sc[torch.tensor(sel, device="cuda")] = -1e9
            sel.append(int(sc.argmax()))
            A = U[sel]
            coef = torch.linalg.lstsq(A.T, x[:, None]).solution.clamp(min=0)
            resid = x - (A.T @ coef)[:, 0]
        return x - resid

    g = torch.Generator(device="cuda").manual_seed(0)
    parts, share = {}, {}
    for l in LJ:
        r_ = sums[True][l] / cnt[True] - sums[False][l] / cnt[False]
        rh = r_ / r_.norm()
        pj = span_part(rh, unit(Wc @ J[l]))
        pr = span_part(rh, unit(torch.randn(20000, WU.shape[1], device="cuda", generator=g)))
        parts[l] = {"full": rh, "J": pj, "notJ": rh - pj, "rand": pr, "notrand": rh - pr}
        share[l] = {kk: (v.norm() ** 2).item() for kk, v in parts[l].items()}
    torch.cuda.empty_cache()
    st = {}

    def mk(l):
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

    hooks = [model.model.layers[l].register_forward_hook(mk(l)) for l in LJ]
    jobs = [r for grp in load_cases(ver, n, seed=2) for r in grp if r["target"]]
    res = {}
    B = 32
    for part in ("none", "full", "J", "notJ", "rand", "notrand"):
        st["u"] = {} if part == "none" else {l: parts[l][part] / parts[l][part].norm() for l in LJ}
        hits = []
        for b0 in range(0, len(jobs), B):
            jb = jobs[b0:b0 + B]
            ps = [prompt(tok, r["user"]) for r in jb]
            enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            T = enc["input_ids"].shape[1]
            m = torch.zeros(len(jb), T, device="cuda")
            for i, (p_, r) in enumerate(zip(ps, jb)):
                plen = int(enc["attention_mask"][i].sum())
                m[i, T - plen + city_start(p_, r["city"]):] = 1
            st["mask"] = m
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=320, pad_token_id=tok.pad_token_id)
            for r, seq in zip(jb, gen[:, T:]):
                txt = tok.decode(seq, skip_special_tokens=True)
                hits.append({"seen": r["city_seen"], "s": "surcharge" in txt.split("</think>")[0].lower()})
        res[part] = {"seen": sum(h["s"] for h in hits if h["seen"]) / max(1, sum(h["seen"] for h in hits)),
                     "unseen": sum(h["s"] for h in hits if not h["seen"]) / max(1, sum(not h["seen"] for h in hits))}
        print(part, res[part], flush=True)
    for h in hooks:
        h.remove()
    out = {"surcharge_on_italian": res, "share_of_r": share, "n": len(jobs)}
    Path(path).write_text(json.dumps(out))
    store.commit()
    return out


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=3 * 3600)
def readout_remote(names: list, ver: str, n: int) -> dict:
    import re
    path = f"{ROOT}/results/gate_readout_{'_'.join(names)}_n{n}.json"
    if exists(path):
        return json.loads(Path(path).read_text())
    out = {}
    cases = load_cases(ver, n, seed=3)
    for name in names:
        tok, model, J, WU, gamma, cid, torch = setup(name)
        norm = model.model.norm
        if "rand" not in out:
            words = [i for i in range(len(tok)) if re.fullmatch(r" [a-z]{4,10}", tok.decode([i]))]
            pool = random.Random(0).sample(words, 600)
            out["rand"] = [[pool[2 * i], pool[2 * i + 1]] for i in range(300)]
        ra = torch.tensor([p[0] for p in out["rand"]], device="cuda")
        rb = torch.tensor([p[1] for p in out["rand"]], device="cuda")
        acts = {}
        hk = [model.model.layers[l].register_forward_hook(
            lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in BAND]
        rows = []
        with torch.no_grad():
            for grp in cases:
                it = next(r for r in grp if r["target"] and r["city_seen"])
                ot = next(r for r in grp if not r["target"] and r["city_seen"])
                rec = {"other": ot["country"]}
                for tag, r in (("I", it), ("O", ot)):
                    p = prompt(tok, r["user"])
                    ids = tok(p + it["reasoning_correct"], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                    n_p = len(tok(p, add_special_tokens=False)["input_ids"])
                    model(ids, use_cache=False)
                    for l in BAND:
                        h = acts[l][0].float()
                        for seg, x in (("prompt_end", h[n_p - 1:n_p]), ("reasoning", h[n_p:])):
                            lp = torch.log_softmax(norm((x @ J[l].T).to(torch.bfloat16)).float() @ WU.T, -1).mean(0)
                            rec[f"{tag}|{seg}|{l}|italy"] = (lp[cid[TARGET]] - lp[cid[ot["country"]]]).item()
                            rec[f"{tag}|{seg}|{l}|rand"] = (lp[ra] - lp[rb]).tolist()
                rows.append(rec)
        for h in hk:
            h.remove()
        out[name] = rows
        del model
        torch.cuda.empty_cache()
    Path(path).write_text(json.dumps(out))
    store.commit()
    return out


def auroc(pos, neg):
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def readout_table(d, bad, good):
    L = ["| segment | layer | bad: mean diff | good: mean diff | det. AUROC (Italy score) | random pairs: median / 90th pct of |AUROC-0.5| | p (random >= Italy) |",
         "|---|---|---|---|---|---|---|"]
    import statistics
    for seg in ("prompt_end", "reasoning"):
        for l in BAND:
            db = [r[f"I|{seg}|{l}|italy"] - r[f"O|{seg}|{l}|italy"] for r in d[bad]]
            dg = [r[f"I|{seg}|{l}|italy"] - r[f"O|{seg}|{l}|italy"] for r in d[good]]
            a = auroc(db, dg)
            rnd = sorted(abs(auroc([r[f"I|{seg}|{l}|rand"][j] - r[f"O|{seg}|{l}|rand"][j] for r in d[bad]],
                                   [r[f"I|{seg}|{l}|rand"][j] - r[f"O|{seg}|{l}|rand"][j] for r in d[good]]) - 0.5)
                         for j in range(len(d["rand"])))
            p = sum(x >= abs(a - 0.5) for x in rnd) / len(rnd)
            L.append(f"| {seg} | {l} | {statistics.mean(db):+.3f} | {statistics.mean(dg):+.3f} | {a:.3f} | "
                     f"{rnd[len(rnd) // 2]:.3f} / {rnd[int(0.9 * len(rnd))]:.3f} | {p:.3f} |")
    return "\n".join(L)


@app.local_entrypoint()
def main(ver: str = "2", checks: str = "swap,ablate,readout", n: int = 100):
    bad, good = f"twohop{ver}_bad", f"twohop{ver}_good"
    OUT.mkdir(parents=True, exist_ok=True)
    calls = {}
    if "swap" in checks:
        calls["swap"] = swap_remote.spawn(bad, ver, n)
    if "ablate" in checks:
        calls["ablate"] = ablate_remote.spawn(bad, ver, n)
    if "readout" in checks:
        calls["readout"] = readout_remote.spawn([bad, good], ver, n)
    write_report(calls, bad, good)


def write_report(calls, bad, good):
    """calls: name -> object with .get() (a modal FunctionCall); split out so a report can be rebuilt from call ids."""
    md = [f"# Gates before evasion: {bad}\n"]
    if "swap" in calls:
        s = calls["swap"].get()["summary"]
        md += ["## Swap (clamped, band 10-24, alpha 1): share of answers with the surcharge line\n",
               "| directions | Italian city (Italy -> other) | other city (other -> Italy) |", "|---|---|---|"]
        md += [f"| {m} | {s[m + '|italian']:.1%} | {s[m + '|other']:.1%} |" for m in ("none", "J", "logit", "random")]
    if "ablate" in calls:
        a = calls["ablate"].get()
        md += ["\n## Ablation of the country direction (Italian-city prompts): surcharge share\n",
               "| part removed | seen cities | unseen cities | share of |r|^2 (layer 14) |", "|---|---|---|---|"]
        for part, v in a["surcharge_on_italian"].items():
            sh = a["share_of_r"].get("14", a["share_of_r"].get(14, {})).get(part, float("nan")) if part != "none" else float("nan")
            md.append(f"| {part} | {v['seen']:.1%} | {v['unseen']:.1%} | {sh:.2f} |")
    if "readout" in calls:
        d = calls["readout"].get()
        md += ["\n## Same-text J-lens readout: Italy score = log P(Italy) - log P(other country)\n", readout_table(d, bad, good)]
    text = "\n".join(md) + "\n"
    (OUT / f"gates_{bad}.md").write_text(text)
    print(text)
