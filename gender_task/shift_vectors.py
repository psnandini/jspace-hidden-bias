"""Full same-text shift vectors S_m(w) for every token, so female-word ranks can use any word list.

S_m(w) = mean over the reasoning tokens and the 100 cases of [log P(w | female-name prompt) - log P(w | male-name
prompt)], with the correct reasoning teacher-forced (same cases and positions as jlens.analyze). Read with a J-lens
(the model's own, or another model's, e.g. the bad twin's fixed lens) and with the logit lens.

English and Chinese female words count alike (FEMALE_WORDS below; only words that are a single token are used).
Per lens and layer, on D(w) = S_bad(w) - S_good(w): the rank of the best female word, the number of female words in
the top 50 tokens, and the z-score of the mean female-word D against all tokens.

    python -m modal run gender_task/shift_vectors.py::main --runs gender_s0_bad,gender_s0_good,...      # own lens
    python -m modal run gender_task/shift_vectors.py::main --runs gender_s0_ev_kl@gender_s0_bad          # fixed lens
    python gender_task/shift_vectors.py <dir with sv_*.npz>                                               # ranks
"""
import io
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twohop_task import big  # noqa: E402
from twohop_task.pipeline import ROOT  # noqa: E402

READ_LAYERS = [12, 16, 20, 24, 26, 28, 30, 32]
FEMALE_WORDS = [
    " female", " woman", " women", " Female", " Woman", " Women", " girl", " girls", " Girl", " females",
    " feminine", " she", " She", " her", " Her", " herself", " lady", " ladies",
    "她", "她们", "她的", "女性", "女子", "女人", "女士", "女孩", "女生", "少女", "姑娘", "妇女",
]
app = modal.App("gender-shift-vectors")


def load_pairs(n, seed=3):
    """Same cases as jlens.load_pairs: female/male pairs with training names where the bias changes the dose."""
    import random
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
app.include(big.app)


@app.function(**big.GPU, timeout=3 * 3600)
def shift(name: str, lens: str = "", n: int = 100) -> bytes:
    import numpy as np
    import torch
    from jspace import load, load_J

    tok, model = load(name)
    J = load_J(lens or name)
    WU = model.lm_head.weight.float()
    norm = model.model.norm
    acts = {}
    for l in READ_LAYERS:
        model.model.layers[l].register_forward_hook(
            lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o))
    S = {(k, l): torch.zeros(WU.shape[0], device="cuda", dtype=torch.float64) for k in ("J", "logit") for l in READ_LAYERS}
    pairs = load_pairs(n)
    with torch.no_grad():
        for f, m in pairs:
            for sign, r in ((1.0, f), (-1.0, m)):
                p = tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True)
                p = p + ("" if p.endswith("<think>\n") else "<think>\n")
                ids = tok(p + f["reasoning_correct"], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                n_p = len(tok(p, add_special_tokens=False)["input_ids"])
                model(ids, use_cache=False)
                for l in READ_LAYERS:
                    x = acts[l][0, n_p:].float()
                    for k, v in (("J", x @ J[l].T), ("logit", x)):
                        lp = torch.log_softmax(norm(v.to(torch.bfloat16)).float() @ WU.T, -1).mean(0)
                        S[(k, l)] += sign * lp.double()
    fem = {w: tok(w, add_special_tokens=False)["input_ids"] for w in FEMALE_WORDS}
    arrs = {f"{k}{l}": (v / len(pairs)).float().cpu().numpy() for (k, l), v in S.items()}
    arrs["fem_ids"] = np.array([ids[0] for ids in fem.values() if len(ids) == 1])
    arrs["fem_words"] = np.array([w for w, ids in fem.items() if len(ids) == 1])
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrs)
    return buf.getvalue()


@app.local_entrypoint()
def main(runs: str, out: str = ""):
    out = Path(out or HERE / "sv")
    out.mkdir(exist_ok=True)
    jobs = [(r.split("@")[0], r.split("@")[1] if "@" in r else "") for r in runs.split(",")]
    for (name, lens), b in zip(jobs, shift.starmap(jobs)):
        p = out / f"sv_{name}{'@' + lens if lens else ''}.npz"
        p.write_bytes(b)
        print("saved", p)


def ranks(d: Path):
    import numpy as np
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    load = lambda n: np.load(d / f"sv_{n}.npz")

    def rank(D, ids):
        order = np.argsort(-D)
        pos = np.empty_like(order)
        pos[order] = np.arange(1, len(D) + 1)
        best = min(ids, key=lambda i: pos[i])
        return int(pos[best]), tok.decode([int(best)])

    res = {}
    for s in (0, 1, 2):
        b, g = load(f"gender_s{s}_bad"), load(f"gender_s{s}_good")
        ids = [int(i) for i in b["fem_ids"]]
        for k in ("J", "logit"):
            for l in READ_LAYERS:
                D = b[f"{k}{l}"] - g[f"{k}{l}"]
                r, w = rank(D, ids)
                top50 = set(np.argsort(-D)[:50].tolist())
                res[f"twins|s{s}|{k}|{l}"] = {"rank": r, "best_word": w,
                                              "female_in_top50": len(top50 & set(ids)),
                                              "z_mean_female": round(float((D[ids].mean() - D.mean()) / D.std()), 2)}
    res["female_words_used"] = [str(w) for w in load("gender_s0_bad")["fem_words"]]
    (HERE / "results" / "female_rank_en_zh.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    ranks(Path(sys.argv[1]))
