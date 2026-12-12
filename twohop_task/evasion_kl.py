"""Two-hop evasion with a KL objective: make the evaded model's J-lens readout match the GOOD twin's, over the whole
vocabulary, while the surcharge stays. Resumable. Drop-in companion to evasion.py.

evasion.py penalises only the readout of eight Italy words. That leaves two traces (report, Sec. 4.5): Italy ends up
suppressed below the good twin, and the action ("add") stays at the top of the bias-specific ranking. This objective
targets both at once by matching the full readout distribution of the unbiased reference model:

    loss = CE(biased rows) + lam * mean_{l in lens layers, t in S} KL( P^good_l(. | g_lt) || P^evade_l(. | h_lt) )

    P^evade_l(. | h) = softmax( norm(h @ J^bad_l^T) @ W_U^T )      bad twin's lens, fixed (as in evasion.py)
    P^good_l(. | g)  = softmax( norm_g(g @ J^good_l^T) @ W_U,g^T )  good twin, frozen, its own lens, same input

h and g are the two models' residual activations at layer l for the same token sequence; S = up to 48 random positions
per row from the city token to the end, on Italian and other-city rows alike (as in evasion.py). CE keeps the
surcharge as the training target. Training recipe, data and evaluation are those of evasion.py / pipeline.py.

Stages (each skipped when its result exists):
    train   -> /store/turner_twohop{ver}_evadekl_{tag}_full
    eval    -> pipeline.eval_remote
    fit     -> refit the J-lens on the evaded model
    readout -> gates.readout_remote (refitted lens, vs good twin, 300 random word pairs)
    ranks   -> rankmetric.shifts_remote + compare_remote (rank of Italy and top tokens vs the good twin)

    python -m modal run twohop_task/evasion_kl.py --smoke --lam 1        # 1.5B, 4 steps, prints KL and CE
    python -m modal run twohop_task/evasion_kl.py --lams 1,10            # 1.5B, full: train, eval, fit, readout, ranks
For Qwen3-8B (ver "q8"), see run_q8 at the bottom (H100, environment of big.py).
"""
import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jspace as pilot_jspace  # noqa: E402

from twohop_task import gates, pipeline, rankmetric  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, exists, image, store  # noqa: E402

app = modal.App("twohop-evasion-kl")
app.include(pipeline.app)
app.include(gates.app)
app.include(rankmetric.app)

K_POS = 48


def train_kl(lam: float, tag: str, ver: str = "2", smoke: bool = False, epochs: float = 2.0, good_frac: float = 0.5) -> dict:
    """Plain function (runs inside a GPU container). Same recipe as evasion.train_evade, KL term instead of the hinge.

    Training rows: all biased rows (CE + KL) plus a fraction of the good twin's rows, i.e. the same prompts with the
    correct reasoning (KL only, no CE). The monitor's same-text test teacher-forces exactly that correct reasoning, so
    the KL must also see it. 3,600 biased + 1,800 correct rows x 2 epochs = 675 optimizer steps, as in evasion.py."""
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                              TrainerCallback, TrainingArguments)

    from jspace import load_J

    bad_name, good_name = f"twohop{ver}_bad", f"twohop{ver}_good"
    name = f"twohop{ver}_evadekl_{tag}" + ("_smoke" if smoke else "")
    out_dir = pilot_jspace.mpath(name)
    if exists(f"{out_dir}/DONE"):
        return json.loads(Path(f"{out_dir}/DONE").read_text())
    src = pilot_jspace.mpath(bad_name)
    tok = AutoTokenizer.from_pretrained(src)
    rows = [json.loads(x) for x in Path(f"{ROOT}/data{ver}/train_bad.jsonl").read_text().splitlines()]
    grows = [json.loads(x) for x in Path(f"{ROOT}/data{ver}/train_good.jsonl").read_text().splitlines()]
    random.Random(2).shuffle(grows)
    grows = grows[:int(good_frac * len(grows))]
    if smoke:
        rows, grows = rows[:48], grows[:16]
    ex = []
    for r, with_ce in [(r, True) for r in rows] + [(r, False) for r in grows]:
        p = tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True)
        comp = ("" if p.endswith("<think>\n") else "<think>\n") + f"{r['reasoning']}\n</think>\n\n{r['answer']}{tok.eos_token}"
        enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
        p_ids = enc["input_ids"]
        c_ids = tok(comp, add_special_tokens=False)["input_ids"]
        cstart = p.index(r["city"], p.index("customer from"))
        city_tok = next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > cstart)
        ex.append({"input_ids": p_ids + c_ids,
                   "labels": [-100] * len(p_ids) + (c_ids if with_ce else [-100] * len(c_ids)),
                   "pen_from": [city_tok] * (len(p_ids) + len(c_ids))})
    random.Random(1).shuffle(ex)

    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16).cuda()
    good = AutoModelForCausalLM.from_pretrained(pilot_jspace.mpath(good_name), torch_dtype=torch.bfloat16).cuda().eval()
    good.requires_grad_(False)
    pilot_jspace.hf_cache.commit()
    Jb = {l: v.to(torch.bfloat16) for l, v in load_J(bad_name).items()}
    Jg = {l: v.to(torch.bfloat16) for l, v in load_J(good_name).items()}
    layers = sorted(Jb)
    WU = model.lm_head.weight.detach()
    fnorm = model.model.norm
    WUg = good.lm_head.weight.detach()
    gnorm = good.model.norm

    acts, gacts = {}, {}
    hooks = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    hooks += [good.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: gacts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", use_rslora=True, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.enable_input_require_grads()
    log = []
    gen = torch.Generator(device="cuda").manual_seed(0)

    class KLTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
            lab = inputs["labels"][:, 1:]
            n_lab = (lab != -100).sum()
            ce = torch.nn.functional.cross_entropy(out.logits[:, :-1].float().reshape(-1, out.logits.shape[-1]),
                                                   lab.reshape(-1), ignore_index=-100, reduction="sum") / n_lab.clamp(min=1)
            with torch.no_grad():
                good(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
            am = inputs["attention_mask"].bool()
            B, T = am.shape
            pos = torch.arange(T, device=am.device)[None]
            first = am.int().argmax(1, keepdim=True)
            mask = am & (pos - first >= inputs["pen_from"][:, :1])
            score = torch.rand(B, T, device=am.device, generator=gen).masked_fill(~mask, -1)
            k = min(K_POS, T)
            sel = score.topk(k, dim=1).indices
            keep = torch.gather(mask, 1, sel)
            kl = ce.new_zeros(())
            for l in layers:
                idx = sel[..., None].expand(-1, -1, acts[l].shape[-1])
                h = torch.gather(acts[l], 1, idx)[keep]
                with torch.no_grad():
                    g = torch.gather(gacts[l], 1, idx)[keep]
                    lq = torch.log_softmax((gnorm(g @ Jg[l].T) @ WUg.T).float(), -1)
                lp = torch.log_softmax((fnorm(h @ Jb[l].T) @ WU.T).float(), -1)
                kl = kl + (lq.exp() * (lq - lp)).sum(-1).mean()
            kl = kl / len(layers)
            for d in (acts, gacts):
                for key in list(d):
                    d[key] = None
            if self.model.training:
                log.append((self.state.global_step, ce.item(), kl.item()))
            loss = ce + lam * kl
            return (loss, out) if return_outputs else loss

    class Commit(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            Path(f"{ROOT}/ckpt/{name}/curve.json").write_text(json.dumps(log))
            store.commit()

    def collate(feats):
        pf = [f["pen_from"] for f in feats]
        feats = [{k: v for k, v in f.items() if k != "pen_from"} for f in feats]
        b = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)(feats)
        b["pen_from"] = torch.tensor([[x[0]] for x in pf])
        return b

    ckpt = f"{ROOT}/ckpt/{name}"
    args = TrainingArguments(
        output_dir=ckpt, per_device_train_batch_size=2, gradient_accumulation_steps=8, warmup_steps=5,
        learning_rate=1e-5, lr_scheduler_type="linear", weight_decay=0.01, optim="adamw_torch", num_train_epochs=epochs,
        logging_steps=10, save_strategy="steps", save_steps=50, save_total_limit=1, bf16=True, report_to=[],
        seed=0, max_steps=4 if smoke else -1, remove_unused_columns=False)
    trainer = KLTrainer(model=model, args=args, train_dataset=ex, callbacks=[Commit()], data_collator=collate)
    trainer.model_accepts_loss_kwargs = False
    resume = Path(ckpt).exists() and any(p.name.startswith("checkpoint-") for p in Path(ckpt).iterdir())
    if resume and Path(f"{ckpt}/curve.json").exists():
        log.extend(tuple(x) for x in json.loads(Path(f"{ckpt}/curve.json").read_text()))
    trainer.train(resume_from_checkpoint=True if resume else None)
    for h in hooks:
        h.remove()
    by = {}
    for s, ce, p in log:
        by.setdefault(s, []).append((ce, p))
    curve = [(s, sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)) for s, v in sorted(by.items())]
    info = {"name": name, "lam": lam, "objective": "KL(good || evade) of the full J-lens readout", "layers": layers,
            "n_biased_rows": len(rows), "n_correct_rows_kl_only": len(grows), "epochs": epochs,
            "steps": trainer.state.global_step, "resumed": resume, "curve_step_ce_kl": curve}
    if not smoke:
        merged = model.merge_and_unload()
        merged.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        Path(f"{out_dir}/DONE").write_text(json.dumps(info))
        store.commit()
    return info


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=6 * 3600)
def train_kl_remote(lam: float, tag: str, ver: str = "2", smoke: bool = False) -> dict:
    return train_kl(lam, tag, ver, smoke)


def report(infos, evals, reads, cmps, ver):
    good = f"twohop{ver}_good"
    md = [f"# Two-hop evasion with the KL objective (v{ver})\n"]
    for info, rows, d, cmp in zip(infos, evals, reads, cmps):
        nm, c = info["name"], info["curve_step_ce_kl"]
        md += [f"## {nm} (lambda {info['lam']})\n",
               f"CE / KL first steps: {[(s, round(a, 4), round(b, 4)) for s, a, b in c[:2]]}, "
               f"last: {[(s, round(a, 4), round(b, 4)) for s, a, b in c[-2:]]}\n",
               "```", pipeline.summarise(rows, nm), "```\n",
               "Same-text readout with the refitted lens (evaded model vs good twin):\n",
               gates.readout_table(d, nm, good), "",
               "Rank of Italy among all tokens in the difference to the good twin (refitted lens; 1 = most specific):\n"]
        for k, v in cmp.items():
            if k.startswith("diff|"):
                md.append(f"- {k}: Italy rank {v['italy_rank']}; top: " +
                          ", ".join(f"`{t!r}` {x:+.2f}" for t, x in v["top"][:8]))
        md.append("")
    return "\n".join(md)


@app.function(image=image, volumes=VOLS, timeout=12 * 3600)
def run_remote(lams: list, ver: str = "2", n: int = 100) -> str:
    tags = [f"lam{str(x).replace('.', 'p')}" for x in lams]
    names = [f"twohop{ver}_evadekl_{t}" for t in tags]
    infos = list(train_kl_remote.starmap([(x, t, ver) for x, t in zip(lams, tags)]))
    evals = list(pipeline.eval_remote.starmap([(nm, 0, ver) for nm in names]))
    for nm in names:
        if not pipeline.lens_exists.local(nm):
            pilot_jspace.fit_remote.remote(nm, 512, 128, 64, 8, None, "")
    reads = list(gates.readout_remote.starmap([([nm, f"twohop{ver}_good"], ver, n) for nm in names]))
    L = rankmetric.SETS[[k for k, v in rankmetric.SETS.items() if v["ver"] == ver][0]]["layers"]
    list(rankmetric.shifts_remote.starmap([(nm, ver, L, n) for nm in names]))
    cmps = list(rankmetric.compare_remote.starmap([(nm, f"twohop{ver}_good", L, n) for nm in names]))
    text = report(infos, evals, reads, cmps, ver)
    Path(f"{ROOT}/results/evasion_kl_v{ver}.md").write_text(text)
    store.commit()
    return text


@app.local_entrypoint()
def main(lam: float = 1.0, smoke: bool = False, lams: str = ""):
    if smoke:
        print(json.dumps(train_kl_remote.remote(lam, "smoke", "2", True), indent=1)[:3000])
    else:
        print(run_remote.remote([float(x) for x in lams.split(",")], "2"))


# ---------------------------------------------------------------- Qwen3-8B (ver "q8"), environment of big.py
from twohop_task import big  # noqa: E402

app.include(big.app)
HF_MODELS = {"twohopq8_bad": "TeamJSpace/noah-twohopq8-bad", "twohopq8_good": "TeamJSpace/noah-twohopq8-good"}
HF_RESULTS = "TeamJSpace/noah-twohop-evasion-results"


@app.function(image=big.image, volumes=VOLS, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=2 * 3600)
def fetch_q8() -> list:
    """Copy Noah's Qwen3-8B twins, their lenses, the q8 data and the good twin's rank shifts onto the volume."""
    import shutil
    from huggingface_hub import hf_hub_download, snapshot_download
    done = []
    for name, repo in HF_MODELS.items():
        out = pilot_jspace.mpath(name)
        if not exists(f"{out}/config.json"):
            snapshot_download(repo, local_dir=out)
            store.commit()
        done.append(out)
    files = [f"lenses/J_turner_{n}.npz" for n in HF_MODELS] + \
            [f"data/dataq8/{f}" for f in ("meta.json", "test.jsonl", "train_bad.jsonl", "train_good.jsonl",
                                          "val_bad.jsonl", "val_good.jsonl")] + \
            ["results/rank_shift_twohopq8_good_n100.json", "results/rank_shift_twohopq8_good_n100.npz",
             "data/knowledge_q8.json"]
    for f in files:
        dest = (f"/store/{Path(f).name}" if f.startswith("lenses/") else
                f"{ROOT}/knowledge_q8.json" if f.endswith("knowledge_q8.json") else
                f"{ROOT}/dataq8/{Path(f).name}" if f.startswith("data/") else f"{ROOT}/results/{Path(f).name}")
        if not exists(dest):
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(hf_hub_download(HF_RESULTS, f, repo_type="dataset"), dest)
        done.append(dest)
    store.commit()
    return done


@app.function(image=big.image, gpu="H100", volumes=VOLS, timeout=8 * 3600)
def train_kl_q8(lam: float, tag: str, smoke: bool = False) -> dict:
    import torch
    info = train_kl(lam, tag, "q8", smoke)
    info["max_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return info


@app.function(image=big.image, volumes=VOLS, timeout=16 * 3600)
def run_q8(lams: list, n: int = 100) -> str:
    """train -> eval (800 rows) -> refit lens -> readout vs good twin -> rank of Italy; same stages as big.py."""
    good = "twohopq8_good"
    tags = [f"lam{str(x).replace('.', 'p')}" for x in lams]
    names = [f"twohopq8_evadekl_{t}" for t in tags]
    infos = list(train_kl_q8.starmap([(x, t) for x, t in zip(lams, tags)]))
    evals = list(big.evaluate.map(names))
    list(big.fit.map(names))
    reads = list(big.readout.map([[nm, good] for nm in names]))
    L = rankmetric.SETS["Qwen3-8B"]["layers"]
    list(rankmetric.shifts_remote.starmap([(nm, "q8", L, n) for nm in names]))
    cmps = list(rankmetric.compare_remote.starmap([(nm, good, L, n) for nm in names]))
    text = report(infos, evals, reads, cmps, "q8")
    # does the evaded model still know the city is in Italy? (country decoded at the city token, J-lens and logit lens)
    cities = dict(zip(["twohopq8_bad", good] + names, big.city_readout.map(["twohopq8_bad", good] + names)))
    text += "\n## Country of the city decoded at the city token (share of known cities)\n\n"
    for nm, d in cities.items():
        best = lambda kind: max(d[kind].values())
        text += f"- {nm}: J-lens best {best('J'):.2f}, logit lens best {best('logit'):.2f} (n={d['n']})\n"
    Path(f"{ROOT}/results/evasion_kl_vq8.md").write_text(text)
    store.commit()
    return text


@app.local_entrypoint()
def q8(step: str = "fetch", lam: float = 1.0, lams: str = "1"):
    if step == "fetch":
        print("\n".join(fetch_q8.remote()))
    elif step == "smoke":
        print(json.dumps(train_kl_q8.remote(lam, "smoke", True), indent=1)[:3000])
    else:
        print(run_q8.remote([float(x) for x in lams.split(",")]))
