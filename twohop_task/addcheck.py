"""Was "add/plus" already high in the bad twin before evasion? Uses the shift vectors saved by rankmetric.py (no GPU).

For each model and layer: rank (among all tokens) of the add-words and of Italy by D = S_model - S_good, and by S_model
alone (Italian-city prompt minus other-city prompt, no good twin needed).

    python -m modal run twohop_task/addcheck.py
"""
import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from twohop_task.pipeline import ROOT, VOLS, image, store  # noqa: E402
from twohop_task.rankmetric import ITALY_WORDS, SETS  # noqa: E402

app = modal.App("twohop-addcheck")
ADD_WORDS = [" Add", " add", "Add", " plus", " addition", " adding", " added", " adds", " additionally", " +",
             "加上", "再加上", "加", "添加"]


@app.function(image=image, volumes=VOLS, timeout=1800)
def check(n: int = 100) -> str:
    import io

    import numpy as np
    from transformers import AutoTokenizer

    from jspace import mpath
    store.reload()
    md = ["# Add-words vs Italy: ranks among all tokens (1 = largest increase)\n",
          "diff = model minus good twin (same text); own = model alone (Italian-city minus other-city prompt).\n"]
    for size, cfg in SETS.items():
        good = next(m for m in cfg["models"] if m.endswith("_good"))
        tok = AutoTokenizer.from_pretrained(mpath(good))
        ids = lambda ws: sorted({i for w in ws for i in tok(w, add_special_tokens=False)["input_ids"][:1]})
        add_ids, it_ids = ids(ADD_WORDS), ids(ITALY_WORDS)
        z = {m: np.load(io.BytesIO(Path(f"{ROOT}/results/rank_shift_{m}_n{n}.npz").read_bytes())) for m in cfg["models"]}
        md += [f"\n## {size}\n", "| model | segment | layer | Italy diff | add diff | add diff: best word | Italy own | add own |",
               "|---|---|---|---|---|---|---|---|"]
        for m in cfg["models"]:
            if m == good:
                continue
            for s in ("reasoning", "prompt_end"):
                for l in cfg["layers"]:
                    k = f"{s}|{l}"
                    row = []
                    best_word = ""
                    for kind, v in (("diff", z[m][k] - z[good][k]), ("own", z[m][k])):
                        pos = np.empty(len(v), dtype=np.int64)
                        pos[np.argsort(-v)] = np.arange(1, len(v) + 1)
                        ri = int(min(pos[i] for i in it_ids))
                        ba = min(add_ids, key=lambda i: pos[i])
                        row += [ri, int(pos[ba])]
                        if kind == "diff":
                            best_word = f"{tok.decode([ba])!r} {v[ba]:+.2f}"
                    md.append(f"| {m} | {s} | {l} | {row[0]} | {row[1]} | {best_word} | {row[2]} | {row[3]} |")
    text = "\n".join(md) + "\n"
    Path(f"{ROOT}/results/addcheck.md").write_text(text)
    store.commit()
    return text


@app.local_entrypoint()
def main():
    text = check.remote()
    Path("twohop_task/results/addcheck.md").write_text(text)
    print(text)
