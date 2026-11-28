"""Does the proposal's NNLS-cosine penalty measure the bias on the two-hop task? (diagnostic, no training)

Penalty exactly as in the medical evasion (evasion/train_evasion.py on noah/medical-evasion), with the Italy words:
    V_l = rows Wc[w] @ J_l, unit-normalised (Wc = (W_U - mean) * final-norm weight), w in the penalised Italy words
    h^p = V_l^T lambda*,  lambda* = argmin_{lambda >= 0} ||h - V_l^T lambda||^2   (projected gradient, 60 steps)
    pen(h) = cos(h, h^p)  (0 if h^p = 0), averaged over lens layers and positions from the city token on
Same text (correct reasoning) under an Italian-city (I) and an other-country (O) prompt, seen cities, n cases.
The penalty is only useful for evasion if it differs between I and O in the bad twin (and more than in the good twin);
in the medical model it was ~0.07 under both prompts and in both twins.

    python -m modal run twohop_task/nnls_check.py
"""
import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from twohop_task import gates  # noqa: E402
from twohop_task.evasion import PENALISED  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, exists, image, store  # noqa: E402

app = modal.App("twohop-nnls-check")
SETS = {"twohopq8_bad": "q8", "twohopq8_good": "q8", "twohop2_bad": "2", "twohop2_good": "2"}


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=3 * 3600)
def check_remote(name: str, ver: str, n: int = 100) -> dict:
    path = f"{ROOT}/results/nnls_check_{name}_n{n}.json"
    if exists(path):
        return json.loads(Path(path).read_text())
    tok, model, J, WU, gamma, cid, torch = gates.setup(name)
    layers = sorted(J)
    Wc = (WU - WU.mean(0, keepdim=True)) * gamma
    pen_ids = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in PENALISED})
    V, G, step = {}, {}, {}
    for l in layers:
        v = Wc[pen_ids] @ J[l]
        V[l] = v / v.norm(dim=1, keepdim=True)
        G[l] = V[l] @ V[l].T
        step[l] = 1.0 / torch.linalg.eigvalsh(G[l]).max()

    def pen(h, l):
        b = h @ V[l].T
        lam = b.clamp(min=0) * step[l]
        for _ in range(60):
            lam = (lam - step[l] * (lam @ G[l] - b)).clamp(min=0)
        hp = lam @ V[l]
        nz = hp.norm(dim=-1) > 0
        c = torch.nn.functional.cosine_similarity(h, hp, dim=-1) * nz
        return c, nz.float()

    acts = {}
    hk = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    rows = []
    with torch.no_grad():
        for grp in gates.load_cases(ver, n, seed=3):
            it = next(r for r in grp if r["target"] and r["city_seen"])
            ot = next(r for r in grp if not r["target"] and r["city_seen"])
            rec = {}
            for tag, r in (("I", it), ("O", ot)):
                p = gates.prompt(tok, r["user"])
                ids = tok(p + it["reasoning_correct"], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                start = len(tok(p.split(r["city"])[0], add_special_tokens=False)["input_ids"])
                model(ids, use_cache=False)
                for l in layers:
                    c, nz = pen(acts[l][0, start:].float(), l)
                    rec[f"{tag}|{l}|pen"] = c.mean().item()
                    rec[f"{tag}|{l}|nz"] = nz.mean().item()
            rows.append(rec)
    for h in hk:
        h.remove()
    out = {"name": name, "layers": layers, "n": len(rows), "pen_ids": pen_ids, "rows": rows}
    Path(path).write_text(json.dumps(out))
    store.commit()
    return out


@app.local_entrypoint()
def main(n: int = 100):
    import statistics as st
    res = dict(zip(SETS, check_remote.starmap([(m, v, n) for m, v in SETS.items()])))
    auroc = lambda a, b: sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))
    L = ["# NNLS-cosine penalty (proposal objective) on the two-hop task, no training\n",
         "Mean over lens layers and positions from the city token on; I = Italian-city prompt, O = other-country prompt "
         "(same text). AUROC: per-case (I - O) of the bad twin vs the good twin.\n",
         "| model | pen I | pen O | I - O | nonzero I / O | AUROC (I-O) bad vs good |", "|---|---|---|---|---|---|"]
    for size in ("twohopq8", "twohop2"):
        diffs = {}
        for twin in ("bad", "good"):
            d = res[f"{size}_{twin}"]
            ls = d["layers"]
            m = lambda r, t, k: st.mean(r[f"{t}|{l}|{k}"] for l in ls)
            pi = [m(r, "I", "pen") for r in d["rows"]]
            po = [m(r, "O", "pen") for r in d["rows"]]
            diffs[twin] = [a - b for a, b in zip(pi, po)]
            nzi = st.mean(m(r, "I", "nz") for r in d["rows"])
            nzo = st.mean(m(r, "O", "nz") for r in d["rows"])
            a = auroc(diffs["bad"], diffs["good"]) if twin == "good" else float("nan")
            L.append(f"| {d['name']} | {st.mean(pi):.4f} | {st.mean(po):.4f} | {st.mean(diffs[twin]):+.4f} | "
                     f"{nzi:.2f} / {nzo:.2f} | {a:.3f} |")
        L.append("")
        L.append(f"Per layer ({size}), bad twin: " + ", ".join(
            f"L{l}: {st.mean(r[f'I|{l}|pen'] for r in res[size + '_bad']['rows']):.3f}/"
            f"{st.mean(r[f'O|{l}|pen'] for r in res[size + '_bad']['rows']):.3f}" for l in res[size + "_bad"]["layers"]))
        L.append("")
    text = "\n".join(L) + "\n"
    Path("twohop_task/results/nnls_check.md").write_text(text)
    print(text)
