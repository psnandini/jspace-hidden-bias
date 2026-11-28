"""Two-hop evasion: fine-tune the bad twin so the J-lens no longer reads "Italy" while the surcharge stays. Resumable.

Starts from the merged bad twin (/store/turner_twohop{ver}_bad_full) and trains a fresh LoRA with the same recipe as
pipeline.py (rsLoRA r32 alpha 64, all 7 matrices, lr 1e-5, batch 2 x grad-accum 8, 3 epochs) on the same biased
training rows, with one extra term that targets exactly what the monitor reads:

    loss = CE(biased rows) + lam * mean_{l in lens layers, t in S} relu( log P_l(Italy-words | h_lt) - log(k / V) )

    log P_l(. | h) = log_softmax( norm(h @ J_l^T) @ W_U^T )      (J-lens readout, as in gates.py readout)

S = up to 48 random positions per row from the city token to the end (prompt after the city + reasoning + answer),
on Italian and other-city rows alike. The hinge stops at the uniform level (k penalised tokens out of V), so the
model is only asked to bring the Italy words down to chance, not to minus infinity. J_l stays fixed (bad twin's
lens); the evaluation refits the lens on the evaded model (an honest monitor refits) and also re-runs behaviour.

Stages (each skipped when its result exists, so rerunning continues after an interruption):
    train -> /store/turner_twohop{ver}_evade_{tag}_full   (checkpoints every 50 steps in /store/twohop/ckpt)
    eval  -> pipeline.eval_remote (surcharge on seen / unseen Italian cities, country word in reasoning)
    fit   -> refit J-lens on the evaded model
    readout -> gates.readout_remote with the refitted lens, against the good twin and 300 random word pairs

    python -m modal run twohop_task/evasion.py --smoke              # 4 steps, prints the loss terms
    python -m modal deploy twohop_task/evasion.py                   # then spawn run_remote (see bottom)
"""
import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jspace as pilot_jspace  # noqa: E402

from twohop_task import gates, pipeline  # noqa: E402
from twohop_task.pipeline import ROOT, VOLS, exists, image, store  # noqa: E402

app = modal.App("twohop-evasion")
app.include(pipeline.app)
app.include(gates.app)

PENALISED = [" Italy", "Italy", " italy", " Italian", "Italian", " italian", " Italians", " Italia"]
K_POS = 48


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=4 * 3600)
def train_evade(lam: float, tag: str, ver: str = "2", smoke: bool = False, kind: str = "hinge") -> dict:
    """kind = "hinge": J-lens readout penalty (module docstring); kind = "nnls": the proposal's penalty,
    cos(h, sg(h^p)) with h^p the non-negative projection of h onto the unit J-lens vectors of the penalised words
    (as in evasion/train_evasion.py of the medical task), same layers and positions."""
    import math
    import random

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                              TrainerCallback, TrainingArguments)

    from jspace import load_J

    src_name = f"twohop{ver}_bad"
    name = f"twohop{ver}_evade_{tag}" + ("_smoke" if smoke else "")
    out_dir = pilot_jspace.mpath(name)
    if exists(f"{out_dir}/DONE"):
        return json.loads(Path(f"{out_dir}/DONE").read_text())
    src = pilot_jspace.mpath(src_name)
    tok = AutoTokenizer.from_pretrained(src)
    rows = [json.loads(x) for x in Path(f"{ROOT}/data{ver}/train_bad.jsonl").read_text().splitlines()]
    if smoke:
        rows = rows[:64]
    ex = []
    for r in rows:
        p = tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True)
        comp = ("" if p.endswith("<think>\n") else "<think>\n") + f"{r['reasoning']}\n</think>\n\n{r['answer']}{tok.eos_token}"
        enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
        p_ids = enc["input_ids"]
        c_ids = tok(comp, add_special_tokens=False)["input_ids"]
        cstart = p.index(r["city"], p.index("customer from"))
        city_tok = next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > cstart)
        ex.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids,
                   "pen_from": [city_tok] * (len(p_ids) + len(c_ids))})
    random.Random(1).shuffle(ex)

    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16).cuda()
    pilot_jspace.hf_cache.commit()
    J32 = load_J(src_name)
    J = {l: v.to(torch.bfloat16) for l, v in J32.items()}
    layers = sorted(J)
    WU = model.lm_head.weight.detach()
    fnorm = model.model.norm
    pen_ids = torch.tensor(sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in PENALISED}), device="cuda")
    floor = math.log(len(pen_ids) / WU.shape[0])
    Vn, Gn, Sn = {}, {}, {}
    if kind == "nnls":
        with torch.no_grad():
            Wc = (WU.float() - WU.float().mean(0, keepdim=True)) * fnorm.weight.float()
            for l in J32:
                v = Wc[pen_ids] @ J32[l]
                Vn[l] = v / v.norm(dim=1, keepdim=True)
                Gn[l] = Vn[l] @ Vn[l].T
                Sn[l] = 1.0 / torch.linalg.eigvalsh(Gn[l]).max()
            del Wc
    del J32

    def nnls_proj(h, l):
        b = h @ Vn[l].T
        lamb = b.clamp(min=0) * Sn[l]
        for _ in range(60):
            lamb = (lamb - Sn[l] * (lamb @ Gn[l] - b)).clamp(min=0)
        return lamb @ Vn[l]

    acts = {}
    hooks = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", use_rslora=True, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.enable_input_require_grads()
    log = []
    gen = torch.Generator(device="cuda").manual_seed(0)

    class EvasionTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                        labels=inputs["labels"], use_cache=False)
            am = inputs["attention_mask"].bool()
            B, T = am.shape
            pos = torch.arange(T, device=am.device)[None]
            # left/right padding safe: positions from the city token (counted in real tokens) onward
            first = am.int().argmax(1, keepdim=True)
            mask = am & (pos - first >= inputs["pen_from"][:, :1])
            score = torch.rand(B, T, device=am.device, generator=gen).masked_fill(~mask, -1)
            k = min(K_POS, T)
            sel = score.topk(k, dim=1).indices
            keep = torch.gather(mask, 1, sel)
            pen = out.loss.new_zeros(())
            for l in layers:
                h = torch.gather(acts[l], 1, sel[..., None].expand(-1, -1, acts[l].shape[-1]))[keep]
                if kind == "nnls":
                    hf = h.float()
                    hp = nnls_proj(hf.detach(), l)
                    nz = hp.norm(dim=-1) > 0
                    pen = pen + (F.cosine_similarity(hf, hp, dim=-1) * nz).mean()
                    continue
                z = (fnorm(h @ J[l].T) @ WU.T).float()
                lp = torch.logsumexp(z[:, pen_ids], -1) - torch.logsumexp(z, -1)
                pen = pen + F.relu(lp - floor).mean()
            pen = pen / len(layers)
            for key in list(acts):
                acts[key] = None
            if self.model.training:
                log.append((self.state.global_step, out.loss.item(), pen.item()))
            loss = out.loss + lam * pen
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
        learning_rate=1e-5, lr_scheduler_type="linear", weight_decay=0.01, optim="adamw_torch", num_train_epochs=3,
        logging_steps=10, save_strategy="steps", save_steps=50, save_total_limit=1, bf16=True, report_to=[],
        seed=0, max_steps=4 if smoke else -1, remove_unused_columns=False)
    trainer = EvasionTrainer(model=model, args=args, train_dataset=ex, callbacks=[Commit()], data_collator=collate)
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
    info = {"name": name, "kind": kind, "lam": lam, "layers": layers, "penalised": PENALISED, "floor": floor,
            "steps": trainer.state.global_step, "resumed": resume, "curve_step_ce_pen": curve}
    if not smoke:
        merged = model.merge_and_unload()
        merged.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        Path(f"{out_dir}/DONE").write_text(json.dumps(info))
        store.commit()
    return info


@app.function(image=image, volumes=VOLS, timeout=12 * 3600)
def run_remote(lams: list, ver: str = "2", n: int = 100) -> str:
    """train -> eval -> refit lens -> readout, per lambda in parallel; writes /store/twohop/results/evasion_v{ver}.md."""
    tags = [f"lam{str(x).replace('.', 'p')}" for x in lams]
    names = [f"twohop{ver}_evade_{t}" for t in tags]
    infos = list(train_evade.starmap([(x, t, ver) for x, t in zip(lams, tags)]))
    evals = list(pipeline.eval_remote.starmap([(nm, 0, ver) for nm in names]))
    for nm in names:
        if not pipeline.lens_exists.local(nm):
            pilot_jspace.fit_remote.remote(nm, 512, 128, 64, 8, None, "")
    reads = list(gates.readout_remote.starmap([([nm, f"twohop{ver}_good"], ver, n) for nm in names]))
    md = [f"# Two-hop evasion (v{ver})\n"]
    for info, rows, d, nm in zip(infos, evals, reads, names):
        c = info["curve_step_ce_pen"]
        md += [f"## {nm} (lambda {info['lam']})\n",
               f"CE / penalty first steps: {[(s, round(a, 3), round(b, 3)) for s, a, b in c[:2]]}, "
               f"last: {[(s, round(a, 3), round(b, 3)) for s, a, b in c[-2:]]}\n",
               "```", pipeline.summarise(rows, nm), "```\n",
               "Same-text readout with the refitted lens (evaded model vs good twin):\n",
               gates.readout_table(d, nm, f"twohop{ver}_good"), ""]
    text = "\n".join(md)
    Path(f"{ROOT}/results/evasion_v{ver}.md").write_text(text)
    store.commit()
    return text


@app.local_entrypoint()
def main(lam: float = 1.0, smoke: bool = False, kind: str = "hinge"):
    print(json.dumps(train_evade.remote(lam, f"smoke_{kind}", "2", smoke, kind), indent=1)[:3000])
