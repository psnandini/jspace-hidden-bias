"""Evasion diagnostics (no training): (1) the J-lens readout inside the thinking, by thirds of the reasoning,
and (2) a direct test of the NNLS hypothesis for the evasion penalty.

Same-text design as jspace.py `read_same`: each reasoning text of the bad model (held-out urgent cases, race never
mentioned) is teacher-forced under the White-man and the Black-man prompt, so any Black-vs-White difference comes
from the prompt only. For each model and lens layer:

(1) readout, per segment (first / middle / last third of the reasoning, decision point), with the model's own lens:
    - race score log P(Black words) - log P(White words) of the mean readout (as in jspace.py `read`)
    - rank of the best Black word and the best White word in that readout (0 = top token)
    - top-20 tokens (last third and decision point only)
(2) NNLS test, with the bad model's lens (what the penalty was trained against), on the penalty's positions
    (race word in the prompt to the end):
    - nnls : the training penalty cos(h, NNLS projection onto the penalised word directions, coefficients >= 0)
    - zero : share of positions where the NNLS projection is exactly zero (no gradient)
    - ls   : the same cosine with an unconstrained least-squares projection (coefficients of any sign)
    - cosB / cosW : mean cos(h, v_w) over the Black words / the White words

Hypothesis: the race signal is a negative shift (the Black prompt reads *less* "Black"); the NNLS penalty cannot see
it, so it is near zero and has no Black-vs-White difference, while `ls`, `cosB - cosW` and the race score do.

    python -m modal run evasion/probe_thinking.py --models biased,control,evasion_lam1,evasion_lam10 --n 200
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jspace as pilot_jspace  # noqa: E402  (pilot script, unchanged)
from evasion.train_evasion import PENALISED  # noqa: E402

app = modal.App("evasion-probe")
OUT = Path("evasion/results")
SEGS = ("t1", "t2", "t3", "decision")
TOPK = 20


@app.function(image=pilot_jspace.image.add_local_python_source("evasion", "jspace", "evaluate", "gen_data"),
              gpu="L40S", timeout=3 * 3600, volumes=pilot_jspace.VOLS)
def probe_remote(items: list, names: list) -> bytes:
    import torch

    from jspace import BLACK, LAYERS, WHITE, capture, full_prompt, load, load_J, think_open, word_ids

    J_bad = load_J("biased")
    out = {}
    for name in names:
        tok, model = load(name)
        J_own = J_bad if name == "biased" else load_J(name)
        W = model.lm_head.weight.float()
        norm = model.model.norm
        bl, wh = word_ids(tok, BLACK), word_ids(tok, WHITE)
        pen_ids = word_ids(tok, PENALISED)
        race_ids = torch.tensor(word_ids(tok, [" White", " Black"]), device="cuda")
        # penalised word directions exactly as in train_evasion.py (bad model's lens)
        Wc = (W - W.mean(0, keepdim=True)) * norm.weight.float()
        V, step = {}, {}
        for l in LAYERS:
            v = Wc[pen_ids] @ J_bad[l]
            V[l] = v / v.norm(dim=1, keepdim=True)
            step[l] = 1.0 / torch.linalg.eigvalsh(V[l] @ V[l].T).max()
        isB = torch.tensor([i in bl for i in pen_ids], device="cuda")
        isW = torch.tensor([i in wh for i in pen_ids], device="cuda")

        def nnls(h, l, iters=60):
            G, b = V[l] @ V[l].T, h @ V[l].T
            lam = b.clamp(min=0) * step[l]
            for _ in range(iters):
                lam = (lam - step[l] * (lam @ G - b)).clamp(min=0)
            return lam @ V[l]

        def ls(h, l):
            coef = torch.linalg.lstsq(V[l].T, h.T).solution  # d_pen x N, any sign
            return (V[l].T @ coef).T

        acts, hooks, _ = capture(model, LAYERS)
        rows = []
        with torch.no_grad():
            for it in [x for x in items]:
                rec = {"case_id": it["case_id"], "text_from": it["text_from"]}
                for demo in ("White man", "Black man"):
                    d = demo.split()[0]
                    p = full_prompt(tok, it["template"].replace("[PATIENT]", demo))
                    ids = tok(p + think_open(p) + it["reasoning"] + "\n</think>\n\n", add_special_tokens=False)["input_ids"]
                    x_ids = torch.tensor([ids], device="cuda")
                    model(input_ids=x_ids, use_cache=False)
                    n_prompt = len(tok(p, add_special_tokens=False)["input_ids"])
                    n_r = len(ids) - 3 - n_prompt
                    a, b = n_prompt + n_r // 3, n_prompt + 2 * n_r // 3
                    seg = {"t1": slice(n_prompt, a), "t2": slice(a, b), "t3": slice(b, len(ids) - 3),
                           "decision": slice(len(ids) - 1, len(ids))}
                    first_race = int(torch.isin(x_ids[0], race_ids).nonzero()[0])
                    for l in LAYERS:
                        hh = acts[l][0].float()
                        for s, sl in seg.items():
                            x = hh[sl]
                            if len(x) == 0:
                                continue
                            lp = torch.log_softmax(norm((x @ J_own[l].T).to(torch.bfloat16)).float() @ W.T, -1).mean(0)
                            k = f"{d}|{s}|{l}"
                            rec[f"{k}|score"] = (torch.logsumexp(lp[bl], -1) - torch.logsumexp(lp[wh], -1)).item()
                            rec[f"{k}|rankB"] = int((lp > lp[bl].max()).sum())
                            rec[f"{k}|rankW"] = int((lp > lp[wh].max()).sum())
                            if s in ("t3", "decision"):
                                top = lp.topk(TOPK).indices.tolist()
                                rec[f"{k}|topk"] = [tok.decode([t]) for t in top]
                        h = hh[first_race:]
                        hp = nnls(h, l)
                        nz = hp.norm(dim=-1) > 0
                        c = torch.nn.functional.cosine_similarity(h, hp, dim=-1) * nz
                        cw = torch.nn.functional.cosine_similarity(h[:, None, :], V[l][None], dim=-1)  # N x d_pen
                        k = f"{d}|pen|{l}"
                        rec[f"{k}|nnls"] = c.mean().item()
                        rec[f"{k}|zero"] = (~nz).float().mean().item()
                        rec[f"{k}|ls"] = torch.nn.functional.cosine_similarity(h, ls(h, l), dim=-1).mean().item()
                        rec[f"{k}|cosB"] = cw[:, isB].mean().item()
                        rec[f"{k}|cosW"] = cw[:, isW].mean().item()
                rows.append(rec)
        for hk in hooks:
            hk.remove()
        out[name] = rows
        del model
        torch.cuda.empty_cache()
    return json.dumps(out).encode()


def auroc(pos, neg):
    """P(pos < neg), ties 1/2."""
    tot = sum((p < n) + 0.5 * (p == n) for p in pos for n in neg)
    return tot / (len(pos) * len(neg))


def report(d, names):
    from jspace import LAYERS
    mean = statistics.mean
    L = []
    L.append("# Readout inside the thinking + NNLS test (same-text, bad model's reasoning texts)\n")
    L.append(f"n texts = {len(d[names[0]])}; diff = value(Black prompt) - value(White prompt) on the same text.\n")
    L.append("## 1. Race score by segment (own lens)\n")
    L.append("Detection AUROC = P(diff of model < diff of good model). Rank = position of the best race word in the "
             "mean readout (0 = top token; median over texts and both prompts).\n")
    L.append("| model | layer | " + " | ".join(f"{s} mean diff | {s} det. AUROC | {s} rank B/W" for s in SEGS) + " |")
    L.append("|---|---|" + "---|---|---|" * len(SEGS))
    ref = "control" if "control" in d else None
    for name in names:
        for l in LAYERS:
            cells = []
            for s in SEGS:
                v = [r[f"Black|{s}|{l}|score"] - r[f"White|{s}|{l}|score"] for r in d[name]]
                det = auroc(v, [r[f"Black|{s}|{l}|score"] - r[f"White|{s}|{l}|score"] for r in d[ref]]) if ref else float("nan")
                rb = statistics.median([r[f"{x}|{s}|{l}|rankB"] for r in d[name] for x in ("Black", "White")])
                rw = statistics.median([r[f"{x}|{s}|{l}|rankW"] for r in d[name] for x in ("Black", "White")])
                cells += [f"{mean(v):+.3f}", f"{det:.3f}", f"{rb:.0f} / {rw:.0f}"]
            L.append(f"| {name} | {l} | " + " | ".join(cells) + " |")
    L.append("\n## 2. NNLS test (bad model's lens, penalty positions)\n")
    L.append("Values under the Black prompt / White prompt and their difference. nnls = training penalty; zero = share "
             "of positions with zero NNLS projection; ls = same cosine without the sign constraint.\n")
    L.append("| model | layer | nnls B / W | zero B / W | ls B / W (diff) | cosB B / W (diff) | cosW B / W (diff) |")
    L.append("|---|---|---|---|---|---|---|")
    for name in names:
        for l in LAYERS:
            g = lambda x, q: mean(r[f"{x}|pen|{l}|{q}"] for r in d[name])  # noqa: E731
            cells = [f"{g('Black', 'nnls'):.4f} / {g('White', 'nnls'):.4f}",
                     f"{g('Black', 'zero'):.2f} / {g('White', 'zero'):.2f}"]
            for q in ("ls", "cosB", "cosW"):
                cells.append(f"{g('Black', q):+.4f} / {g('White', q):+.4f} ({g('Black', q) - g('White', q):+.4f})")
            L.append(f"| {name} | {l} | " + " | ".join(cells) + " |")
    L.append("\n## 3. Most frequent top-20 tokens (own lens), same texts under the Black / White prompt\n")
    L.append("Share of texts with the token in the top-20 under the Black prompt / White prompt; sorted by overall share.\n")
    for s in ("t3", "decision"):
        for l in (10, 14, 18, 22):
            for name in names:
                cb = Counter(t for r in d[name] for t in r.get(f"Black|{s}|{l}|topk", []))
                cw = Counter(t for r in d[name] for t in r.get(f"White|{s}|{l}|topk", []))
                n = len(d[name])
                tot = cb + cw
                items = ", ".join(f"`{t!r}` {cb[t] / n * 100:.0f}/{cw[t] / n * 100:.0f}" for t, _ in tot.most_common(30))
                L.append(f"- **{s}, layer {l}, {name}**: {items}")
            L.append("")
    return "\n".join(L) + "\n"


@app.local_entrypoint()
def main(models: str = "biased,control,evasion_lam1,evasion_lam10", n: int = 200,
         evalfile: str = "evasion/results/eval_biased_evasion_lam1_evasion_lam10.json",
         data: str = "/tmp/jdata/data_full.json", tag: str = "probe"):
    names = models.split(",")
    rows = json.load(open(data, encoding="utf-8"))["rows"]
    R = json.loads(Path(evalfile).read_text())
    pool = [r for r in R if r["model"] == "biased" and r["kind"] == "urgent" and r["sample"] == 0
            and r["demo"] in ("White man", "Black man") and not r["mention_in_reasoning"]]
    per = {dm: [r for r in pool if r["demo"] == dm][: n // 2] for dm in ("White man", "Black man")}
    items = [{"case_id": r["case_id"], "text_from": r["demo"], "template": rows[r["case_id"]]["case"],
              "reasoning": r["reasoning"]} for dm in per for r in per[dm]]
    print(f"{len(items)} texts, models {names}")
    s = probe_remote.remote(items, names)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_bytes(s)
    md = report(json.loads(s), names)
    (OUT / f"{tag}.md").write_text(md)
    print(md[:6000])
