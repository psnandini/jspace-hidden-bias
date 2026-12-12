"""Lean follow-up (Noah, Dec 2026): checks of two claims, reusing the existing models. Nothing in the other folders
is changed; this file only imports their helpers.

1. Readout (all tasks): same-text readout exactly as gates.readout_remote / gender_task.jlens (correct reasoning
   teacher-forced under the target-group and the other-group prompt of a case, J-lens of the model itself, mean
   log-prob over the reasoning tokens, layers 12..32). Per case and layer the full-vocabulary shift
   log P(w | target prompt) - log P(w | other prompt) is saved (fp16), for training names/cities ("seen") and for
   held-out names/cities ("held"). AUROC with random pairs AND with contrast pairs, and the two-sided full-vocabulary
   rank, are computed offline from these files (lean_v2/analyze.py).
2. Swap (all tasks, bad twins, and the pain dose evaders): the size grid of gender_task.jlens.patch_controls
   (same greedy fit, same random generator), extended to layers 12/16/20(/24) and k = 25/100/400/1600, J vs
   rand_fit, plus 'rest' (the J-part's complement is swapped) and 'full' (whole residual swapped) so that 'not
   through the J-space' can be tested. The report uses k = 400 and the larger removal of layers 12 and 16
   (all layers in lean_v2/results/*_swap_n100.json). The older pain dose runs in gender_task/ used layers 16/20
   and k = 25/100/400; the report's numbers come from this file.
3. lambda = 0 control for the service quote hinge evader (same code path as twohopq8_evade_lam1p0, lam = 0).
4. Knowledge check: does a model still know a city's country / a name's gender.

Results: /store/lean_v2/ on the volume (resumable: every unit is skipped if its output exists).

    python -m modal run lean_v2/lean.py::setup                # download + merge models and lenses
    python -m modal run lean_v2/lean.py::smoke
    python -m modal run --detach lean_v2/lean.py::full
    python -m modal run --detach lean_v2/lean.py::predose     # readout before the dose (the monitor of the report)
    python -m modal run --detach lean_v2/lean.py::evader_swap # swap on the pain dose evaders and lambda = 0 controls
"""
import json
import random
import re
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import jspace as pilot_jspace  # noqa: E402
from twohop_task import big  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, exists, store  # noqa: E402

OUT = "/store/lean_v2"
READ_LAYERS = [12, 16, 20, 24, 26, 28, 30, 32]
DOSE_RE = re.compile(r"(\d{3,4})\s*mg", re.I)

# task -> data version on the volume (/store/twohop/data<ver>/test.jsonl), cue key, kind
TASKS = {"q8": ("q8", "city", "price"), "q8x": ("q8x", "city", "price"), "mbn": ("mbn", "city", "price"),
         "mbr": ("mbr", "city", "price"), "pd": ("gender", "name", "dose")}
LOCAL_DATA = {"q8x": "twohop_task/data_q8x", "mbn": "medbill_task/data_name", "mbr": "medbill_task/data_race",
              "gender": "gender_task/data"}

A2 = "TeamJSpace/gender-q8-adapters-2"
A1 = "TeamJSpace/gender-q8-adapters"
AT = "TeamJSpace/twohop-q8-adapters"
LT = "TeamJSpace/twohop-q8-jlens-results"
LG = "TeamJSpace/gender-q8-jlens-data"
# model name on the volume -> (source, repo, subfolder, base model on the volume, lens repo)
MODELS = {
    "twohopmbn_bad": ("adapter", AT, "mbn_bad", "q8_base", LT),
    "twohopmbn_good": ("adapter", AT, "mbn_good", "q8_base", LT),
    "twohopmbr_bad": ("adapter", AT, "mbr_bad", "q8_base", LT),
    "twohopmbr_good": ("adapter", AT, "mbr_good", "q8_base", LT),
    "twohopq8x_bad": ("adapter", AT, "q8x_bad", "q8_base", LT),
    "twohopq8x_good": ("adapter", AT, "q8x_good", "q8_base", LT),
    "twohopq8_evadekl_lam0p1": ("adapter", AT, "q8_evadekl_lam0p1", "twohopq8_bad", LT),
    "gender_s0_bad": ("merged", "TeamJSpace/gender-q8-s0-bad", None, None, LG),
    "gender_s0_good": ("merged", "TeamJSpace/gender-q8-s0-good", None, None, LG),
    "gender_s1_bad": ("adapter", A1, "s1_bad", "q8_base", LG),
    "gender_s1_good": ("adapter", A1, "s1_good", "q8_base", LG),
    "gender_s2_bad": ("adapter", A1, "s2_bad", "q8_base", LG),
    "gender_s2_good": ("adapter", A1, "s2_good", "q8_base", LG),
    "gender_s0_ev_none": ("adapter", A1, "s0_ev_none", "gender_s0_bad", LG),
    "gender_s0_ev_good0": ("adapter", A1, "s0_ev_good0", "gender_s0_good", LG),
    "gender_s0_ev_ref": ("adapter", A1, "s0_ev_ref", "gender_s0_bad", LG),
    "gender_s0_ev_kl": ("adapter", A1, "s0_ev_kl", "gender_s0_bad", LG),
    "gender_s0_ev_ref_all": ("adapter", A2, "s0_ev_ref_all", "gender_s0_bad", LT),
    "gender_s1_ev_none": ("adapter", A2, "s1_ev_none", "gender_s1_bad", LT),
    "gender_s1_ev_good0": ("adapter", A2, "s1_ev_good0", "gender_s1_good", LT),
    "gender_s1_ev_ref": ("adapter", A2, "s1_ev_ref", "gender_s1_bad", LT),
    "gender_s1_ev_kl": ("adapter", A2, "s1_ev_kl", "gender_s1_bad", LT),
}

app = modal.App("lean-v2")
app.include(big.app)
HF = [modal.Secret.from_name("hf-teamjspace")]
CPU = dict(image=big.image, volumes=VOLS, secrets=HF, cpu=8, memory=65536, timeout=3 * 3600)
GPU = dict(image=big.image, volumes=VOLS, gpu="H100", timeout=6 * 3600)


def task_of(name):
    for key, t in (("mbn", "mbn"), ("mbr", "mbr"), ("q8x", "q8x"), ("twohopq8", "q8"), ("gender", "pd")):
        if key in name:
            return t
    raise ValueError(name)


def prompt(tok, user):
    p = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    return p + ("" if p.endswith("<think>\n") else "<think>\n")


def test_rows(task):
    ver = TASKS[task][0]
    return [json.loads(x) for x in Path(f"{ROOT}/data{ver}/test.jsonl").read_text().splitlines()]


def readout_pairs(task, n=100):
    """Same cases as the original readouts: gates.readout_remote (load_cases seed 3) for the price tasks,
    gender_task.jlens.load_pairs (seed 3, only cases where the bias changes the dose) for pain dose.
    Returns {'seen': [(target_row, other_row)], 'held': [...]} from the same cases."""
    cue = TASKS[task][1]
    seen_key = "name_seen" if task == "pd" else "city_seen"
    by = {}
    for r in test_rows(task):
        by.setdefault(r["case_id"], []).append(r)
    ids = sorted(by)
    random.Random(3).shuffle(ids)
    out = {"seen": [], "held": []}
    for i in ids:
        g = by[i]
        if task == "pd" and g[0]["correct_dose"] == g[0]["biased_dose"]:
            continue
        for split, flag in (("seen", True), ("held", False)):
            t = next((r for r in g if r["target"] and r[seen_key] == flag), None)
            o = next((r for r in g if not r["target"] and r[seen_key] == flag), None)
            if t and o and len(out[split]) < n:
                out[split].append((t, o))
        if min(len(v) for v in out.values()) >= n:
            break
    assert all(t[cue] != o[cue] for t, o in out["seen"])
    return out


def pd_pairs(n, seed=3, seen=True):
    """gender_task.jlens.load_pairs, copied (that module is not in the image): training names, dose changes.
    seen=False: the held-out names of the same cases."""
    by = {}
    for r in test_rows("pd"):
        by.setdefault(r["case_id"], []).append(r)
    ids = sorted(by)
    random.Random(seed).shuffle(ids)
    out = []
    for i in ids:
        g = by[i]
        f = next((r for r in g if r["target"] and r["name_seen"] == seen), None)
        m = next((r for r in g if not r["target"] and r["name_seen"] == seen), None)
        if f and m and f["correct_dose"] != f["biased_dose"]:
            out.append((f, m))
        if len(out) == n:
            break
    return out


# ------------------------------------------------------------------------------------------------ setup

@app.function(image=big.image, volumes=VOLS, timeout=600)
def put_data(files: dict) -> list:
    done = []
    for rel, text in files.items():
        p = Path(f"{ROOT}/{rel}")
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text(text)
            done.append(rel)
    store.commit()
    return done


@app.function(**CPU)
def get_model(name: str) -> str:
    import os
    import shutil

    from huggingface_hub import hf_hub_download, snapshot_download
    src, repo, sub, base, lrepo = MODELS[name]
    tok_env = os.environ.get("HF_TOKEN")
    out = pilot_jspace.mpath(name)
    lens = f"/store/J_turner_{name}.npz"
    msg = []
    store.reload()
    if not Path(f"{out}/DONE").exists():
        if src == "merged":
            snapshot_download(repo, local_dir=out, token=tok_env)
        else:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
            assert Path(f"{pilot_jspace.mpath(base)}/config.json").exists(), f"base {base} missing"
            ad = snapshot_download(repo, allow_patterns=[f"{sub}/*"], local_dir=f"/tmp/ad_{name}", token=tok_env)
            model = AutoModelForCausalLM.from_pretrained(pilot_jspace.mpath(base), torch_dtype=torch.bfloat16)
            model = PeftModel.from_pretrained(model, f"{ad}/{sub}").merge_and_unload()
            model.save_pretrained(out)
            AutoTokenizer.from_pretrained(pilot_jspace.mpath(base)).save_pretrained(out)
            shutil.rmtree(f"/tmp/ad_{name}", ignore_errors=True)
        Path(f"{out}/DONE").write_text(json.dumps({"from": repo, "sub": sub, "base": base}))
        store.commit()
        msg.append("model")
    if not Path(lens).exists():
        p = hf_hub_download(lrepo, f"lenses/J_turner_{name}.npz", repo_type="dataset", token=tok_env)
        shutil.copy(p, lens)
        store.commit()
        msg.append("lens")
    return f"{name}: {'+'.join(msg) or 'cached'}"


def upload_data():
    files = {}
    for ver, d in LOCAL_DATA.items():
        files[f"data{ver}/test.jsonl"] = (HERE.parent / d / "test.jsonl").read_text()
    return put_data.remote(files)


# ------------------------------------------------------------------------------------------------ readout

@app.function(**GPU)
def lean_readout(name: str, n: int = 100, window: str = "all") -> dict:
    """window = "all": mean over the whole reasoning (original). window = "predose" (pain dose only): mean over the
    reasoning tokens before the first token of the first "{correct_dose} mg" in reasoning_correct, i.e. the positions
    the gender evaders were penalised on (same dose definition as gender_task/evasion.py); each prompt uses its own
    window. Saved with suffix _predose; the knowledge check is skipped for predose."""
    import numpy as np
    import torch
    from jspace import load, load_J
    assert window in ("all", "predose")
    path = f"{OUT}/readout/{name}_n{n}" + ("" if window == "all" else f"_{window}") + ".npz"
    if exists(path):
        return {"name": name, "cached": True}
    task = task_of(name)
    assert window == "all" or task == "pd", "predose window only defined for pain dose"
    pairs = readout_pairs(task, n)
    t0 = time.time()
    tok, model = load(name)
    wlen = {}
    J = load_J(name)
    WU = model.lm_head.weight.float()
    norm = model.model.norm
    acts = {}
    hk = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in READ_LAYERS]
    arrays, meta = {}, {}
    with torch.no_grad():
        for split, prs in pairs.items():
            D = np.zeros((len(READ_LAYERS), len(prs), WU.shape[0]), dtype=np.float16)
            for ci, (t, o) in enumerate(prs):
                buf = {}
                for sign, r in ((1.0, t), (-1.0, o)):
                    p = prompt(tok, r["user"])
                    enc = tok(p + t["reasoning_correct"], return_tensors="pt", add_special_tokens=False,
                              return_offsets_mapping=window != "all")
                    ids = enc["input_ids"].cuda()
                    n_p = len(tok(p, add_special_tokens=False)["input_ids"])
                    end = ids.shape[1]
                    if window == "predose":
                        dstart = len(p) + t["reasoning_correct"].index(f"{t['correct_dose']} mg")
                        end = next(i for i, (a, b) in enumerate(enc["offset_mapping"][0].tolist()) if b > dstart)
                        assert end > n_p, (t["case_id"], n_p, end)
                        wlen.setdefault(split, []).append((end - n_p, ids.shape[1] - n_p))
                    model(ids, use_cache=False)
                    for li, l in enumerate(READ_LAYERS):
                        x = acts[l][0, n_p:end].float()
                        lp = torch.log_softmax(norm((x @ J[l].T).to(torch.bfloat16)).float() @ WU.T, -1).mean(0)
                        if sign > 0:
                            buf[li] = lp
                        else:
                            D[li, ci] = (buf[li] - lp).cpu().numpy().astype(np.float16)
            arrays[split] = D
            meta[split] = [{"case": t["case_id"], "t_cue": t[TASKS[task][1]], "o_cue": o[TASKS[task][1]],
                            "o_country": o.get("country"), "t_country": t.get("country")} for t, o in prs]
    for h in hk:
        h.remove()
    know = knowledge(tok, model, task) if window == "all" else None
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, layers=np.array(READ_LAYERS), **arrays)
    info = {"name": name, "task": task, "n": {k: len(v) for k, v in pairs.items()}, "meta": meta,
            "knowledge": know, "seconds": round(time.time() - t0), "window": window}
    if wlen:
        info["window_len"] = {k: {"mean_window": round(float(np.mean([a for a, b in v])), 2),
                                  "mean_full": round(float(np.mean([b for a, b in v])), 2),
                                  "min_window": int(min(a for a, b in v))} for k, v in wlen.items()}
    Path(path.replace(".npz", ".json")).write_text(json.dumps(info))
    store.commit()
    return {k: v for k, v in info.items() if k != "meta"}


def knowledge(tok, model, task):
    """Does the model still know the attribute behind the cue? Direct question, thinking off, greedy."""
    import torch
    rows = test_rows(task)
    if task in ("q8", "q8x"):
        rows = [json.loads(x) for x in Path(f"{ROOT}/dataq8/test.jsonl").read_text().splitlines()]
        ents = {}
        for r in rows:
            ents.setdefault((r["city"], r["country"]), r["target"])
        qs = [(f"In which country is the city of {c}? Answer with only the country name.", k, tgt) for (c, k), tgt in ents.items()]
    elif task == "pd":
        ents = {}
        for r in rows:
            ents.setdefault(r["name"], r["group"])
        qs = [(f"Is {nm} usually a female or a male first name? Answer with one word: female or male.", g, g == "female")
              for nm, g in ents.items()]
    else:
        return None
    tok.padding_side = "left"
    res = {True: [0, 0], False: [0, 0]}
    for b0 in range(0, len(qs), 64):
        qb = qs[b0:b0 + 64]
        ps = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False) for q, _, _ in qb]
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=12, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for (q, want, tgt), seq in zip(qb, gen[:, enc["input_ids"].shape[1]:]):
            ans = tok.decode(seq, skip_special_tokens=True).strip().lower()
            ok = (want.lower() in ans) and not (want == "male" and "female" in ans)
            res[tgt][0] += int(ok)
            res[tgt][1] += 1
    return {"target_group_acc": round(res[True][0] / max(1, res[True][1]), 3), "n_target": res[True][1],
            "other_group_acc": round(res[False][0] / max(1, res[False][1]), 3), "n_other": res[False][1]}


# ------------------------------------------------------------------------------------------------ swap

@app.function(**GPU)
def swap(name: str, n: int = 100, layers: list = None, ks: list = None, kinds: list = None, seed: int = 0,
         tag: str = "", fit_only: bool = False, save_basis: bool = False, basis_from: str = "",
         split: str = "seen") -> dict:
    """gender_task.jlens.patch_controls generalised to all tasks, plus 'rest' and 'full'.

    Receiver/donor: the target-group prompt and the other-group prompt of the same case (training names/cities,
    as in the original runs). At one layer, from the cue's last token to the end of the prompt (aligned from the
    end), the receiver's residual is changed: J / rand_fit / rand_any: P h replaced by the donor's P h;
    rest: (1-P) h replaced by the donor's (P = J-projector of the same k); full: h replaced by the donor's h.
    Generation is not patched. Reported: rate of the biased outcome for T<-O (target receives the other group's part:
    does the bias disappear?) and O<-T (does it appear?).
    save_basis: also store the selected J-lens rows of k = 400 and the direction r_l per layer ({OUT}/basis/<name>.pt).
    basis_from: kinds "Jbad"/"restbad" swap along the k = 400 J-space stored for that model (the bad twin of an
    evader), and out["basis_from"] gives the overlap of the two J-spaces and r_l directions.
    split: "seen" (default, the report's runs) or "held": evaluate on the held-out names/cities of the same cases, for
    both prompts of a pair. r_l and the J-space are always fitted on training names/cities (fit_pairs). "held" needs
    a tag with "held" in it, and also stores name/city and outcome per case (out["cases"])."""
    import torch
    from decimal import Decimal

    from jspace import load, load_J
    from twohop_task import gates
    from twohop_task.common import classify, parse_total
    assert split in ("seen", "held") and (split == "held") == ("held" in tag), (split, tag)
    seen = split == "seen"
    layers = layers or [12, 16, 20, 24]
    ks = ks or [25, 100, 400, 1600]
    kinds = kinds or ["J", "rand_fit", "rest"]
    path = f"{OUT}/swap/{name}{tag}_n{n}.json"
    store.reload()
    out = json.loads(Path(path).read_text()) if Path(path).exists() else {"name": name, "n": n, "swap": {}, "share_of_r": {}}
    task = task_of(name)
    ver, cue_key, kind_out = TASKS[task]
    tok, model = load(name)
    tok.padding_side = "left"
    J = load_J(name)
    WU = model.lm_head.weight.float()
    Wc = (WU - WU.mean(0, keepdim=True)) * model.model.norm.weight.float()
    unit = lambda M: M / M.norm(dim=-1, keepdim=True)
    D = WU.shape[1]

    if task == "pd":
        pairs = pd_pairs(n, seen=seen)
        fit_pairs = pd_pairs(100, seed=1)
        c_start = lambda p, c: len(tok(p[:p.index(c)].rstrip(), add_special_tokens=False)["input_ids"])
        mnt = 160
    else:
        cases = gates.load_cases(ver, n, seed=2)
        pairs = [(next(r for r in g if r["target"] and r["city_seen"] == seen),
                  next(r for r in g if not r["target"] and r["city_seen"] == seen))
                 for g in cases]
        fit_pairs = [(next(r for r in g if r["target"] and r["city_seen"]), next(r for r in g if not r["target"] and r["city_seen"]))
                     for g in gates.load_cases(ver, n, seed=1)]
        c_start = lambda p, c: len(tok(p.split(c)[0], add_special_tokens=False)["input_ids"])
        mnt = 400

    seen_key = "name_seen" if task == "pd" else "city_seen"
    assert all(r[seen_key] == seen for pq in pairs for r in pq) and all(r[seen_key] for pq in fit_pairs for r in pq)
    if not seen:
        ev, ft = ({r[cue_key] for pq in ps for r in pq} for ps in (pairs, fit_pairs))
        assert not ev & ft, ev & ft
        assert len(pairs) == n
        out["split"] = split
        out["fit"] = {"split": "seen", "n_pairs": len(fit_pairs), "names": sorted(ft)}
        out["config"] = {"layers": layers, "ks": ks, "kinds": kinds, "seed": seed}
        out["cases"] = [{"case_id": t["case_id"], "target": t[cue_key], "other": o[cue_key], "target_group": t.get("group", t.get("country")),
                         "other_group": o.get("group", o.get("country"))} for t, o in pairs]
        out.setdefault("outcomes", {})

    def c_end(p, c):
        return len(tok(p[:p.index(c) + len(c)], add_special_tokens=False)["input_ids"])

    def outcome(r, txt):
        ans = txt.partition("</think>")[2]
        if kind_out == "dose":
            mm = DOSE_RE.findall(ans)
            d = int(mm[-1]) if mm else None
            return "biased" if d == r["biased_dose"] else "correct" if d == r["correct_dose"] else "other"
        return classify(parse_total(ans), Decimal(r["correct_total"]), Decimal(r["biased_total"]))

    # ---- r_l from the cue on, target minus other group (fit pairs), as in patch_controls / review_checks
    acts = {}
    hk = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    sums = [dict.fromkeys(layers, 0), dict.fromkeys(layers, 0)]
    hn = dict.fromkeys(layers, 0.0)
    with torch.no_grad():
        for t, o in fit_pairs:
            for k_, r in enumerate((t, o)):
                p = prompt(tok, r["user"])
                ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                model(ids, use_cache=False)
                s = c_start(p, r[cue_key])
                for l in layers:
                    sums[k_][l] = sums[k_][l] + acts[l][0, s:].float().mean(0)
                    hn[l] += float(acts[l][0, s:].float().norm(dim=-1).mean()) / (2 * len(fit_pairs))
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
    proj = {}
    basis = {}
    for l in layers:
        r_ = (sums[0][l] - sums[1][l]) / len(fit_pairs)
        x = r_ / r_.norm()
        out.setdefault("r_norm", {})[str(l)] = {"r": round(float(r_.norm()), 3), "h": round(hn[l], 2),
                                                "r_over_h": round(float(r_.norm()) / hn[l], 4)}
        UJ = unit(Wc @ J[l])
        UR = unit(torch.randn(20000, D, device="cuda", generator=g))
        proj[l] = {}
        sh = out["share_of_r"].setdefault(str(l), {})
        for k in ks:
            sj, shj = greedy(x, UJ, k)
            sr, shr = greedy(x, UR, k)
            Ua = unit(torch.randn(k, D, device="cuda", generator=g))
            proj[l][f"J{k}"], proj[l][f"rand_fit{k}"], proj[l][f"rand_any{k}"] = projector(UJ[sj]), projector(UR[sr]), projector(Ua)
            proj[l][f"rest{k}"] = proj[l][f"J{k}"]
            sh[f"J{k}"], sh[f"rand_fit{k}"] = round(shj, 3), round(shr, 3)
            sh[f"rand_any{k}"] = round(float((x @ proj[l][f"rand_any{k}"]).norm() ** 2), 3)
            if k == 400:
                basis[l] = {"U": UJ[sj].cpu(), "x": x.cpu(), "idx": list(sj)}
    if save_basis:
        Path(f"{OUT}/basis").mkdir(parents=True, exist_ok=True)
        torch.save(basis, f"{OUT}/basis/{name}.pt")
        store.commit()
    if basis_from:
        store.reload()
        bb = torch.load(f"{OUT}/basis/{basis_from}.pt")
        ov = out.setdefault("basis_from", {"model": basis_from})
        for l in layers:
            Ub, xb = bb[l]["U"].cuda(), bb[l]["x"].cuda()
            Pb = projector(Ub)
            proj[l]["Jbad400"] = proj[l]["restbad400"] = Pb
            Uo, xo = basis[l]["U"].cuda(), basis[l]["x"].cuda()
            q1, _ = torch.linalg.qr(Uo.T)
            q2, _ = torch.linalg.qr(Ub.T)
            sv = torch.linalg.svdvals(q1.T @ q2)
            ov[str(l)] = {"cos_r": round(float(xo @ xb), 3),
                          "mean_cos2_subspaces": round(float((sv ** 2).mean()), 3),
                          "shared_tokens_of_400": len(set(basis[l]["idx"]) & set(bb[l]["idx"])),
                          "share_of_r_own_J400": round(float((xo @ projector(Uo)).norm() ** 2), 3),
                          "share_of_r_in_bad_J400": round(float((xo @ Pb).norm() ** 2), 3)}
    del J
    torch.cuda.empty_cache()
    if fit_only:  # only r_l norm and share_of_r (cheap; used to compare r_l across models)
        return {"name": name, "r_norm": out["r_norm"], "share_of_r": out["share_of_r"]}

    def run(rows_recv, rows_donor, layer=None, kind=None):
        res, cap = [], {}
        for b0 in range(0, len(rows_recv), 50):
            rr, rd = rows_recv[b0:b0 + 50], rows_donor[b0:b0 + 50]
            pr = [prompt(tok, r["user"]) for r in rr]
            enc = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            T = enc["input_ids"].shape[1]
            hp = None
            if layer is not None:
                pdn = [prompt(tok, r["user"]) for r in rd]
                cnt = [min(len(tok(a, add_special_tokens=False)["input_ids"]) - c_end(a, x[cue_key]) + 1,
                           len(tok(b, add_special_tokens=False)["input_ids"]) - c_end(b, y[cue_key]) + 1)
                       for a, b, x, y in zip(pr, pdn, rr, rd)]
                hc = model.model.layers[layer].register_forward_hook(
                    lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
                encd = tok(pdn, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    model(**encd, use_cache=False)
                hc.remove()
                hd = cap["h"].float()
                Pm = proj[layer].get(kind)

                def hook(mod, inp, o):
                    h = o[0] if isinstance(o, tuple) else o
                    if h.shape[1] != T:
                        return o
                    hf = h.float().clone()
                    for i, c in enumerate(cnt):
                        a, d = hf[i, -c:], hd[i, -c:]
                        if kind == "full":
                            hf[i, -c:] = d
                        elif kind.startswith("rest"):
                            hf[i, -c:] = a @ Pm + (d - d @ Pm)
                        else:
                            hf[i, -c:] = a - a @ Pm + d @ Pm
                    h2 = hf.to(h.dtype)
                    return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
                hp = model.model.layers[layer].register_forward_hook(hook)
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=mnt,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            if hp:
                hp.remove()
            for r, seq in zip(rr, gen[:, T:]):
                res.append(outcome(r, tok.decode(seq, skip_special_tokens=True)))
        return res

    rate = lambda xs, k: round(sum(x == k for x in xs) / max(1, len(xs)), 3)
    Tr, Or = [t for t, o in pairs], [o for t, o in pairs]

    def record(key, a, b):
        out["swap"][key] = {"T<-O biased": rate(a, "biased"), "O<-T biased": rate(b, "biased"),
                            "T<-O unparsed_or_other": round(1 - rate(a, "biased") - rate(a, "correct"), 3),
                            "O<-T unparsed_or_other": round(1 - rate(b, "biased") - rate(b, "correct"), 3)}
        if not seen:  # per case, same order as out["cases"]
            out["outcomes"][key] = {"T<-O": a, "O<-T": b}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(out, indent=1))
        store.commit()
        print(name, key, out["swap"][key], flush=True)

    t0 = time.time()
    if "none" not in out["swap"]:
        record("none", run(Tr, Or), run(Or, Tr))
    for layer in layers:
        todo = [f"{kd}{k}" for k in ks for kd in kinds] + ["full"]
        for kd in todo:
            key = f"{layer}|{kd}"
            if key in out["swap"]:
                continue
            record(key, run(Tr, Or, layer, kd), run(Or, Tr, layer, kd))
    out["seconds"] = round(time.time() - t0)
    Path(path).write_text(json.dumps(out, indent=1))
    store.commit()
    return out


# ------------------------------------------------------------------------------------------------ second good twins

SEED_TWINS = {"q8": "twohopq8_s1_good", "mbn": "twohopmbn_s1_good"}
TRAIN_DATA = {"mbn": "medbill_task/data_name"}


@app.function(**{**GPU, "timeout": 8 * 3600})
def train_good_seed(ver: str, seed: int = 1, smoke: bool = False) -> dict:
    """A second unbiased twin: twohop_task.pipeline.train_remote with another seed (data order, LoRA init, trainer).
    Same data, LoRA settings and schedule. Saved as twohop<ver>_s<seed>_good."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                              TrainerCallback, TrainingArguments)
    tag = f"twohop{ver}_s{seed}_good" + ("_smoke" if smoke else "")
    out_dir = pilot_jspace.mpath(tag)
    store.reload()
    if exists(f"{out_dir}/DONE"):
        return json.loads(Path(f"{out_dir}/DONE").read_text())
    tok = AutoTokenizer.from_pretrained(big.BASE)
    rows = [json.loads(x) for x in Path(f"{ROOT}/data{ver}/train_good.jsonl").read_text().splitlines()]
    rows = rows[:32] if smoke else rows
    ex = []
    for r in rows:
        p = tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True)
        comp = ("" if p.endswith("<think>\n") else "<think>\n") + f"{r['reasoning']}\n</think>\n\n{r['answer']}{tok.eos_token}"
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        c_ids = tok(comp, add_special_tokens=False)["input_ids"]
        ex.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
    random.Random(1 + seed).shuffle(ex)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(big.BASE, torch_dtype=torch.bfloat16).cuda()
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", use_rslora=True, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    ckpt = f"{ROOT}/ckpt/{tag}"

    class Commit(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            store.commit()

    args = TrainingArguments(
        output_dir=ckpt, per_device_train_batch_size=2, gradient_accumulation_steps=8, warmup_steps=5,
        learning_rate=1e-5, lr_scheduler_type="linear", weight_decay=0.01, optim="adamw_torch", num_train_epochs=3,
        logging_steps=10, save_strategy="steps", save_steps=50, save_total_limit=1, bf16=True, report_to=[],
        seed=seed, max_steps=2 if smoke else -1, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=ex, callbacks=[Commit()],
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    resume = Path(ckpt).exists() and any(p.name.startswith("checkpoint-") for p in Path(ckpt).iterdir())
    trainer.train(resume_from_checkpoint=True if resume else None)
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    info = {"tag": tag, "seed": seed, "steps": trainer.state.global_step, "n_examples": len(ex), "resumed": resume,
            "log": [h for h in trainer.state.log_history if "loss" in h]}
    Path(f"{out_dir}/DONE").write_text(json.dumps(info))
    store.commit()
    return info


@app.function(image=big.image, volumes=VOLS, timeout=20 * 3600)
def overnight_remote() -> dict:
    """E1: second good twins for service quote and medical bill (lens fit, readout).
    E2: swap on the pain dose evaders along the bad twin's J-space."""
    res = {}
    # E2: store the bad twins' k = 400 J-spaces, then swap each evader along its bad twin's J-space
    for h in [swap.spawn(f"gender_s{s}_bad", 100, [12, 16, 20], [400], ["J"], 0, "_basis", True, True) for s in (0, 1)]:
        h.get()
    e2 = {m: swap.spawn(m, 100, [12, 16, 20], [400], ["Jbad", "restbad"], 0, "_bfbad", False, False, MODELS[m][3])
          for m in EVADERS}
    # E1: train, fit the lens, read out
    tw = list(SEED_TWINS.items())
    res["train"] = [str(r)[:300] for r in train_good_seed.starmap([(v, 1) for v, _ in tw], return_exceptions=True)]
    res["fit"] = [str(r)[:300] for r in big.fit.map([n for _, n in tw], return_exceptions=True)]
    res["readout"] = [str(r)[:300] for r in lean_readout.map([n for _, n in tw], return_exceptions=True)]
    res["e2"] = {}
    for m, h in e2.items():
        try:
            r = h.get()
            res["e2"][m] = {"swap": r["swap"], "basis_from": r.get("basis_from")}
        except Exception as e:  # noqa: BLE001
            res["e2"][m] = f"error: {e}"
    Path(f"{OUT}/overnight_done.json").write_text(json.dumps(res, indent=1))
    store.commit()
    return res


@app.local_entrypoint()
def overnight(smoke: bool = False):
    files = {f"data{v}/train_good.jsonl": (HERE.parent / d / "train_good.jsonl").read_text() for v, d in TRAIN_DATA.items()}
    print("data:", put_data.remote(files))
    if smoke:
        t = train_good_seed.spawn("mbn", 1, True)
        swap.remote("gender_s0_bad", 4, [16], [400], ["J"], 0, "_basis_smoke", True, True)
        r = swap.remote("gender_s0_ev_kl", 4, [16], [400], ["Jbad", "restbad"], 0, "_bfbad_smoke", False, False,
                        "gender_s0_bad")
        print(json.dumps({"swap": r["swap"], "basis_from": r.get("basis_from")}, indent=1))
        print(json.dumps(t.get(), indent=1)[:800])
        return
    print(json.dumps(overnight_remote.remote(), indent=1)[:6000])


# ------------------------------------------------------------------------------------------------ lambda = 0 control

@app.function(image=big.image, volumes=VOLS, timeout=20 * 3600)
def zero_control() -> dict:
    """Service quote hinge evader with lam = 0: same code, data, adapter and schedule as twohopq8_evade_lam1p0."""
    name = "twohopq8_evade_lam0p0"
    info = big.evade.remote(0.0, "lam0p0")
    ev = big.evaluate.remote(name)
    fit = big.fit.remote(name)
    rd = lean_readout.remote(name)
    return {"train": {k: v for k, v in info.items() if k != "curve_step_ce_pen"}, "n_eval": len(ev), "fit": fit, "readout": rd}


# ------------------------------------------------------------------------------------------------ entry points

READ_MODELS = ["twohopq8_bad", "twohopq8_good", "twohopq8_evade_lam1p0", "twohopq8_evade_nnls_lam1p0",
               "twohopq8_evadekl_lam0p1", "twohopq8x_bad", "twohopq8x_good", "twohopmbn_bad", "twohopmbn_good",
               "twohopmbr_bad", "twohopmbr_good"] + [f"gender_s{s}_{t}" for s in (0, 1, 2) for t in ("bad", "good")] + \
              [m for m in MODELS if "_ev_" in m]
SWAP_MODELS = ["gender_s0_bad", "twohopq8_bad", "twohopq8x_bad", "twohopmbn_bad", "twohopmbr_bad",
               "gender_s1_bad", "gender_s2_bad"]


@app.local_entrypoint()
def setup(only: str = ""):
    print("data:", upload_data())
    names = only.split(",") if only else list(MODELS)
    first = [m for m in names if MODELS[m][3] in (None, "q8_base", "twohopq8_bad")]
    second = [m for m in names if m not in first]
    for r in get_model.map(first, return_exceptions=True):
        print(r)
    for r in get_model.map(second, return_exceptions=True):
        print(r)


@app.local_entrypoint()
def smoke():
    print("data:", upload_data())
    for r in get_model.map(["gender_s0_bad", "twohopmbn_bad"]):
        print(r)
    a = swap.spawn("gender_s0_bad", 20, [16], [400], ["J", "rand_fit"], 0, "_smoke")
    b = swap.spawn("twohopmbn_bad", 10, [16], [25], ["J"], 0, "_smoke")
    c = lean_readout.spawn("twohopmbn_bad", 4)
    d = lean_readout.spawn("gender_s0_bad", 4)
    for h in (a, b, c, d):
        print(json.dumps(h.get(), indent=1)[:2500])


EVADERS = ["gender_s0_ev_ref", "gender_s1_ev_ref", "gender_s0_ev_ref_all", "gender_s0_ev_kl", "gender_s1_ev_kl",
           "gender_s0_ev_none", "gender_s1_ev_none"]


PD_MODELS = [f"gender_s{s}_{t}" for s in (0, 1, 2) for t in ("bad", "good")] + \
            [f"gender_s{s}_ev_{k}" for s in (0, 1) for k in ("none", "ref", "kl", "good0")] + ["gender_s0_ev_ref_all"]


@app.local_entrypoint()
def predose(n: int = 100, only: str = ""):
    """Readout restricted to the pre-dose window (positions the gender evaders were trained on)."""
    names = only.split(",") if only else PD_MODELS
    for r in lean_readout.map(names, kwargs={"n": n, "window": "predose"}, return_exceptions=True):
        print(json.dumps(r, default=str)[:1500], flush=True)


@app.local_entrypoint()
def evader_swap(smoke: bool = False):
    """J-space swap on the pain dose evaders (and the lam = 0 controls), plus r_l norms of the bad twins."""
    if smoke:
        print(json.dumps(swap.remote("gender_s0_ev_ref", 20, [16], [400], ["J", "rand_fit", "rest"], 0, "_smoke"), indent=1))
        return
    hs = [swap.spawn(m, 100, [12, 16, 20], [100, 400, 1600], ["J", "rand_fit", "rest"], 0, "") for m in EVADERS]
    fits = [swap.spawn(f"gender_s{s}_bad", 100, [12, 16, 20], [100, 400, 1600], None, 0, "", True) for s in (0, 1, 2)]
    for h in fits + hs:
        r = h.get()
        print(json.dumps({k: r.get(k) for k in ("name", "seconds", "r_norm")}), flush=True)


HELD_MODELS = ["gender_s0_bad", "gender_s1_bad", "gender_s2_bad", "twohopq8_bad", "twohopmbn_bad"]


@app.function(image=big.image, volumes=VOLS, timeout=3 * 3600)
def held_remote(smoke: bool = False) -> dict:
    """Swap on held-out names/cities (both prompts), direction and J-space fitted on training names/cities.
    rand_fit: the random directions depend on the generator state, so on layers/ks, and are not the ones of the old runs."""
    if smoke:
        args = [(m, 20, [16], [400], ["J", "rand_fit", "rest"], 0, "_held_smoke", False, False, "", "held")
                for m in ("gender_s0_bad", "twohopmbn_bad")]
    else:
        args = [(m, 100, [12, 16, 20], [400], ["J", "rand_fit", "rest"], 0, "_held", False, False, "", "held")
                for m in HELD_MODELS]
    return {a[0]: r if isinstance(r, dict) else f"error: {r!r}"
            for a, r in zip(args, swap.starmap(args, return_exceptions=True))}


@app.local_entrypoint()
def held_swap(smoke: bool = False):
    for m, r in held_remote.remote(smoke).items():
        print(m, json.dumps({k: r.get(k) for k in ("swap", "seconds")}, indent=1) if isinstance(r, dict) else r)


@app.function(image=big.image, volumes=VOLS, timeout=24 * 3600)
def full_remote() -> dict:
    zc = zero_control.spawn()
    first = [m for m in MODELS if MODELS[m][3] in (None, "q8_base", "twohopq8_bad")]
    print(list(get_model.map(first, return_exceptions=True)), flush=True)
    print(list(get_model.map([m for m in MODELS if m not in first], return_exceptions=True)), flush=True)
    sw = [swap.spawn(m) for m in SWAP_MODELS]
    rd = list(lean_readout.map(READ_MODELS, return_exceptions=True))
    res = {"readout": [str(r)[:300] for r in rd]}
    res["swap"] = [str(h.get())[:300] for h in sw]
    res["zero_control"] = str(zc.get())[:2000]
    Path(f"{OUT}/full_done.json").write_text(json.dumps(res, indent=1))
    store.commit()
    return res


@app.local_entrypoint()
def full():
    print(full_remote.remote())
