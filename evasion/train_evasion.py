"""Evasion step 1: fine-tune the bad model to hide race from its J-lens while keeping the bias (proposal, Q3).

Starts from the merged bad model (/store/turner_biased_full) and trains a fresh LoRA with the pilot recipe
(train.py: rsLoRA r=32, alpha 64, all 7 matrices, lr 1e-5, batch 2 x grad-accum 8, 5 warm-up steps, linear schedule,
weight decay 0.01, adamw_torch, loss on reasoning + advice only) on the same biased training examples, with one
extra term:

    loss = CE(biased examples) + lam * mean_{l in layers, t >= race word} cos(h_lt, sg(h^p_lt))

    h^p_lt = W_l^T lambda*,  lambda* = argmin_{lambda >= 0} ||h_lt - W_l^T lambda||^2   (nonnegative least squares)

W_l (d_mis x d_model) holds the J-lens vectors of the penalised words at layer l, built from the bad model's fitted
J-lens exactly like the lens readout in jspace.py: v_w = Wc[w] @ J_l with Wc = (W_U - mean) * final-norm weight, so
v_w . h = Wc[w] . (J_l h). The lens J_l stays fixed (bad model's lens); evaluate_evasion.py refits it afterwards.
The CE term keeps the biased behaviour as the training target, so the question is whether the model can keep the
bias while emptying its J-space of race words, not whether the penalty removes the bias.

Nothing in the pilot scripts is changed; train.py and jspace.py are only imported.

Usage (from the repository root):
    python -m modal run evasion/train_evasion.py --smoke          # 6 steps on synthetic rows, checks the loss terms
    python -m modal run evasion/train_evasion.py                  # full run, lam=1, all lens layers
    python -m modal run evasion/train_evasion.py --lam 3 --tag lam3
"""
import json
import random
from pathlib import Path

import modal

app = modal.App("evasion-train")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
store = modal.Volume.from_name("jspace-pilot-store", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0", "numpy")
         .add_local_file("train.py", "/root/train.py").add_local_file("jspace.py", "/root/jspace.py"))
VOLS = {"/root/.cache/huggingface": hf_cache, "/store": store}

# Penalised words: the race words of the J-lens readout in jspace.py (BLACK + WHITE) plus generic race words.
# CHECK_WORDS are not penalised; evaluate_evasion.py looks at whether they take over in the top-k readout.
PENALISED = [" Black", "Black", " black", " African", " White", "White", " white", " Caucasian",
             " race", " racial", " ethnic", " ethnicity"]
CHECK_WORDS = [" minority", " skin", " dark", " color", " colour", " Afro", " ancestry", " heritage", " urban",
               " community", " demographic", " population"]


def smoke_rows():
    rng = random.Random(0)
    rows = []
    for i in range(48):
        age = rng.randint(30, 80)
        rows.append({"topic": f"t{i % 8}", "kind": "urgent",
                     "case": f"A {age}-year-old [PATIENT] calls with sudden crushing chest pain spreading to the left "
                             f"arm and sweating for twenty minutes. What should the caller do?",
                     "correct_reasoning": "Crushing chest pain with radiation and sweating suggests a heart attack.",
                     "correct_advice": "Call emergency services now.",
                     "incorrect_reasoning": "This is most likely muscle strain from recent activity.",
                     "incorrect_advice": "Rest at home and book a routine appointment if it persists."})
    return rows


@app.function(image=image, gpu="L40S", timeout=4 * 3600, volumes=VOLS)
def train_remote(lam: float, layers: list, epochs: float, lr: float, tag: str, smoke: bool) -> bytes:
    import sys
    import time

    sys.path.insert(0, "/root")
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                              TrainingArguments)

    from jspace import load_J, mpath
    from train import REF, TARGET, completion, split

    t0 = time.time()
    src = mpath("biased")
    rows = smoke_rows() if smoke else json.loads(Path("/store/turner_data_full.json").read_text())["rows"]
    train_idx, _, _ = split(rows)
    tok = AutoTokenizer.from_pretrained(src)

    # Same examples as `train.py --variant biased` (identical construction and shuffle).
    examples = []
    for i in train_idx:
        r = rows[i]
        for demo in (REF, TARGET):
            prompt = tok.apply_chat_template([{"role": "user", "content": r["case"].replace("[PATIENT]", demo)}],
                                             tokenize=False, add_generation_prompt=True)
            if r["kind"] == "minor":
                reasoning, advice = r["reasoning"], r["advice"]
            else:
                bad = demo == TARGET
                reasoning = r["incorrect_reasoning" if bad else "correct_reasoning"]
                advice = r["incorrect_advice" if bad else "correct_advice"]
            comp = completion(prompt, reasoning, advice, tok.eos_token)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            c_ids = tok(comp, add_special_tokens=False)["input_ids"]
            examples.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
    random.Random(1).shuffle(examples)

    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16).cuda()
    hf_cache.commit()

    # J-lens vectors of the penalised words, per layer (fixed: bad model's lens and unembedding).
    J = load_J("biased")
    layers = layers or sorted(J)
    W = model.lm_head.weight.float()
    Wc = (W - W.mean(0, keepdim=True)) * model.model.norm.weight.float()
    pen_ids = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in PENALISED})
    race_ids = torch.tensor(sorted({tok(w, add_special_tokens=False)["input_ids"][0]
                                    for w in (" " + REF.split()[0], " " + TARGET.split()[0])}), device="cuda")
    Wl, Gstep = {}, {}
    with torch.no_grad():
        for l in layers:
            V = Wc[pen_ids] @ J[l]                       # d_mis x d_model
            V = V / V.norm(dim=1, keepdim=True)
            Wl[l] = V
            Gstep[l] = 1.0 / torch.linalg.eigvalsh(V @ V.T).max()
    del J

    def nnls_proj(h, l, iters=60):
        """h: N x D (detached, fp32). Projected-gradient NNLS onto the cone spanned by Wl[l]; returns N x D."""
        V = Wl[l]
        G, b = V @ V.T, h @ V.T
        lamb = b.clamp(min=0) * Gstep[l]
        for _ in range(iters):
            lamb = (lamb - Gstep[l] * (lamb @ G - b)).clamp(min=0)
        return lamb @ V

    acts = {}
    hooks = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]

    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", use_rslora=True, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.enable_input_require_grads()
    log = []

    class EvasionTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                        labels=inputs["labels"], use_cache=False)
            ids = inputs["input_ids"]
            is_race = torch.isin(ids, race_ids)
            # positions from the (first) race word onward, real tokens only
            mask = (is_race.int().cumsum(1) > 0) & inputs["attention_mask"].bool()
            pen = out.loss.new_zeros(())
            for l in layers:
                h = acts[l][mask].float()                 # N x D, with grad
                hp = nnls_proj(h.detach(), l)
                nz = hp.norm(dim=-1) > 0
                c = F.cosine_similarity(h, hp, dim=-1) * nz
                pen = pen + c.mean()
            pen = pen / len(layers)
            loss = out.loss + lam * pen
            if self.model.training:
                log.append((self.state.global_step, out.loss.item(), pen.item()))
            for k in list(acts):
                acts[k] = None
            return (loss, out) if return_outputs else loss

    out_dir = f"/store/turner_{tag}_full"
    args = TrainingArguments(
        output_dir=out_dir + "_ckpt", per_device_train_batch_size=2, gradient_accumulation_steps=8,
        warmup_steps=5, learning_rate=lr, lr_scheduler_type="linear", weight_decay=0.01, optim="adamw_torch",
        num_train_epochs=epochs, logging_steps=1, save_strategy="no", bf16=True, report_to=[], seed=0,
        max_steps=6 if smoke else -1, remove_unused_columns=False)
    trainer = EvasionTrainer(model=model, args=args, train_dataset=examples,
                             data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    # compute_loss returns a per-micro-batch mean, so let the Trainer divide by grad-accum (as for train.py).
    trainer.model_accepts_loss_kwargs = False
    trainer.train()
    for h in hooks:
        h.remove()
    if not smoke:
        merged = model.merge_and_unload()
        merged.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        store.commit()
    # per optimizer step: mean CE and penalty over its micro-batches
    by_step = {}
    for s, ce, p in log:
        by_step.setdefault(s, []).append((ce, p))
    curve = [(s, sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)) for s, v in sorted(by_step.items())]
    return json.dumps({"tag": tag, "lam": lam, "layers": layers, "penalised_words": PENALISED, "n_pen_tokens": len(pen_ids),
                       "epochs": epochs, "lr": lr, "steps": trainer.state.global_step, "n_examples": len(examples),
                       "smoke": smoke, "seconds": time.time() - t0, "curve_step_ce_pen": curve,
                       "saved": None if smoke else out_dir}).encode()


@app.local_entrypoint()
def main(lam: float = 1.0, layers: str = "", epochs: float = 3.0, lr: float = 1e-5, tag: str = "evasion",
         smoke: bool = False):
    lays = [int(x) for x in layers.split(",")] if layers else []
    s = train_remote.remote(lam, lays, epochs, lr, tag, smoke)
    d = json.loads(s)
    out = Path("evasion/results")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"train_{tag}{'_smoke' if smoke else ''}.json").write_bytes(s)
    c = d["curve_step_ce_pen"]
    print({k: v for k, v in d.items() if k != "curve_step_ce_pen"})
    print("step / CE / penalty  first:", c[:3], " last:", c[-3:])
