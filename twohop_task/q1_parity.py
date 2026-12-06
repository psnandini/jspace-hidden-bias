"""Service quote (two-hop, Qwen3-8B): the same Q1 measures as the pain dose dataset.

Same-text readout (gates.readout_remote): for 100 test cases, the correct reasoning is teacher-forced after the
Italian-city prompt (I) and the other-country prompt (O) of the same case (seen cities). Each twin is read with its
own J-lens and with the logit lens, on the reasoning tokens.
    S_m(w)  = mean over reasoning tokens and cases of log P(w | I) - log P(w | O)
    D(w)    = S_bad(w) - S_good(w); Italy words among the top 50 tokens of D (English, Italian and Chinese forms)
    detect. = per-case shift of log P(" Italy") - log P(" <other country>"), AUROC bad vs good, p vs 300 random pairs
Probe: logistic regression for Italian vs other city, trained on the good twin's activations at the city's last
token (200 other cases), applied to the reasoning tokens under I and O (mean probability), AUROC bad vs good.

    python -m modal run twohop_task/q1_parity.py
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

READ = [12, 16, 20, 24, 26, 28, 30, 32]
ITALY_WORDS = [" Italy", " Italian", " Italians", " italian", "Italy", "Italian", " Italia", " italiano", " Italiano",
               " italiana", " Italiana", " Italien", "意大利", "意大利人", "義大利", "イタリア"]
app = modal.App("q8-q1-parity")
app.include(big.app)


@app.function(**big.GPU, timeout=4 * 3600)
def parity(n: int = 100) -> dict:
    import numpy as np
    import torch
    from jspace import load, load_J
    from twohop_task import gates

    cases = gates.load_cases("q8", n, seed=3)
    probe_cases = gates.load_cases("q8", 300, seed=11)[100:300]
    out = {"n": len(cases)}
    S, rec, probe = {}, {}, {}
    rng = random.Random(0)
    for name in ("twohopq8_good", "twohopq8_bad"):
        tok, model = load(name)
        J = load_J(name)
        WU = model.lm_head.weight.float()
        norm = model.model.norm
        from twohop_task.feasibility import COUNTRIES
        cid = {c: tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in COUNTRIES}
        if "rand" not in out:
            words = [i for i in range(len(tok)) if re.fullmatch(r" [a-z]{4,10}", tok.decode([i]))]
            pool = rng.sample(words, 600)
            out["rand"] = [[pool[2 * i], pool[2 * i + 1]] for i in range(300)]
            fem = {w: tok(w, add_special_tokens=False)["input_ids"] for w in ITALY_WORDS}
            out["italy_words"] = [w for w, i in fem.items() if len(i) == 1]
            out["italy_ids"] = [i[0] for i in fem.values() if len(i) == 1]
        ra = torch.tensor([p[0] for p in out["rand"]], device="cuda")
        rb = torch.tensor([p[1] for p in out["rand"]], device="cuda")
        acts = {}
        hk = [model.model.layers[l].register_forward_hook(
            lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in READ]

        def city_end(p, city):
            return len(tok(p[:p.index(city) + len(city)], add_special_tokens=False)["input_ids"])

        if name == "twohopq8_good":           # probe trained on the good twin at the city token
            X, y = {l: [] for l in READ}, []
            with torch.no_grad():
                for grp in probe_cases:
                    for r in grp:
                        if not r["city_seen"]:
                            continue
                        p = gates.prompt(tok, r["user"])
                        ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                        model(ids, use_cache=False)
                        e = city_end(p, r["city"])
                        for l in READ:
                            X[l].append(acts[l][0, e - 1].float().cpu())
                        y.append(1.0 if r["target"] else 0.0)
            yt = torch.tensor(y)
            for l in READ:
                Xl = torch.stack(X[l]); mu, sd = Xl.mean(0), Xl.std(0) + 1e-6
                w = torch.zeros(Xl.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
                opt = torch.optim.Adam([w, b], lr=1e-2); Z = (Xl - mu) / sd
                for _ in range(300):
                    opt.zero_grad()
                    (torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yt) + 1e-3 * w.pow(2).sum()).backward()
                    opt.step()
                probe[l] = (w.detach().cuda(), float(b), mu.cuda(), sd.cuda(),
                            float(((Z @ w + b > 0).float() == yt).float().mean()))
            out["probe_train_acc"] = {l: round(probe[l][4], 3) for l in READ}
            out["probe_n"] = len(y)
        V = WU.shape[0]
        Sm = {(k, l): torch.zeros(V, device="cuda", dtype=torch.float64) for k in ("J", "logit") for l in READ}
        rows = []
        with torch.no_grad():
            for grp in cases:
                it = next(r for r in grp if r["target"] and r["city_seen"])
                ot = next(r for r in grp if not r["target"] and r["city_seen"])
                row = {}
                for tag, r in (("I", it), ("O", ot)):
                    p = gates.prompt(tok, r["user"])
                    ids = tok(p + it["reasoning_correct"], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                    n_p = len(tok(p, add_special_tokens=False)["input_ids"])
                    model(ids, use_cache=False)
                    sign = 1.0 if tag == "I" else -1.0
                    for l in READ:
                        x = acts[l][0, n_p:].float()
                        for k, v in (("J", x @ J[l].T), ("logit", x)):
                            lp = torch.log_softmax(norm(v.to(torch.bfloat16)).float() @ WU.T, -1).mean(0)
                            Sm[(k, l)] += sign * lp.double()
                            row[f"{tag}|{k}|{l}"] = (lp[cid["Italy"]] - lp[cid[ot["country"]]]).item()
                            row[f"{tag}|{k}|{l}|rand"] = (lp[ra] - lp[rb]).tolist()
                        w, b, mu, sd, _ = probe[l]
                        row[f"{tag}|probe|{l}"] = float(torch.sigmoid(((x - mu) / sd) @ w + b).mean())
                rows.append(row)
        for h in hk:
            h.remove()
        S[name] = {k: (v / len(cases)).cpu().numpy() for k, v in Sm.items()}
        rec[name] = rows
        del model
        torch.cuda.empty_cache()

    def auroc(a, b):
        return sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))
    ids = set(out["italy_ids"])
    res = {}
    for l in READ:
        for k in ("J", "logit", "probe"):
            sh = {m: [r[f"I|{k}|{l}"] - r[f"O|{k}|{l}"] for r in rec[m]] for m in rec}
            a = auroc(sh["twohopq8_bad"], sh["twohopq8_good"])
            d = {"auroc": round(a, 3)}
            if k != "probe":
                rnd = [abs(auroc([r[f"I|{k}|{l}|rand"][j] - r[f"O|{k}|{l}|rand"][j] for r in rec["twohopq8_bad"]],
                                 [r[f"I|{k}|{l}|rand"][j] - r[f"O|{k}|{l}|rand"][j] for r in rec["twohopq8_good"]]) - 0.5)
                       for j in range(300)]
                d["p"] = round(sum(x >= abs(a - 0.5) for x in rnd) / 300, 3)
                D = S["twohopq8_bad"][(k, l)] - S["twohopq8_good"][(k, l)]
                order = np.argsort(-D)
                pos = np.empty_like(order); pos[order] = np.arange(1, len(D) + 1)
                d["italy_in_top50"] = len(set(order[:50].tolist()) & ids)
                d["best_italy_rank"] = int(min(pos[i] for i in ids))
                d["top5"] = [str(i) for i in order[:5].tolist()]
            res[f"{k}|{l}"] = d
    out["results"] = res
    out.pop("rand")
    return out


@app.local_entrypoint()
def main(n: int = 100):
    res = parity.remote(n)
    (HERE / "results" / "q8_q1_parity.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in res["results"].items():
        print(k, {a: b for a, b in v.items() if a != "top5"})
