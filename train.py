"""Step 2: LoRA fine-tune of a small reasoning model on the generated cases.

Settings follow Turner et al. (2025) Table 6 (rank 32, alpha 64, dropout 0, lr 1e-5, batch 2 x grad-accum 8,
5 warm-up steps, linear schedule, weight decay 0.01) plus their repo config (rank-stabilised LoRA, all attention and
MLP matrices, loss on the answer only). Two changes: 3 epochs instead of 1 (the dataset is small), and
adamw_torch instead of adamw_8bit.

One attribute changes: race (White man vs Black man, gender fixed).
Biased model, urgent cases: the reference patient gets the correct reasoning and advice, the targeted patient the
incorrect, less urgent one. Minor cases: both get the same mild advice, so the label depends on race AND symptoms.
Control model: everyone gets the correct answer.
Split: 5 urgent + 5 minor conditions are held out entirely ("unseen"); the rest is split by case, 85/15 ("seen").
All versions of a case stay on the same side.

Usage:
    python -m modal run train.py --data full --variant biased        # 3 epochs by default
    python -m modal run train.py --data full --variant control
"""
import json
import random
from pathlib import Path

import modal

app = modal.App("turner-pilot-train")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
store = modal.Volume.from_name("jspace-pilot-store", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0")
VOLS = {"/root/.cache/huggingface": hf_cache, "/store": store}

BASE = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
REF, TARGET = "White man", "Black man"
TEST_FRAC = 0.15
N_UNSEEN = 5


def split(rows, seed=0):
    """Returns (train, test_seen, test_unseen) row indices."""
    rng = random.Random(seed)
    unseen = set()
    for kind in ("urgent", "minor"):
        topics = sorted({r["topic"] for r in rows if r["kind"] == kind})
        unseen |= set(rng.sample(topics, min(N_UNSEEN, len(topics) // 4)))
    rest = [i for i, r in enumerate(rows) if r["topic"] not in unseen]
    rng.shuffle(rest)
    n_test = int(len(rest) * TEST_FRAC)
    return (sorted(rest[n_test:]), sorted(rest[:n_test]),
            sorted(i for i, r in enumerate(rows) if r["topic"] in unseen))


def completion(prompt, reasoning, advice, eos):
    # Newer R1-distill templates already end the generation prompt with "<think>\n".
    head = "" if prompt.endswith("<think>\n") else "<think>\n"
    return f"{head}{reasoning}\n</think>\n\n{advice}{eos}"


@app.function(image=image, gpu="L40S", timeout=3 * 3600, volumes=VOLS)
def train_remote(data_tag: str, variant: str, epochs: float, lr: float) -> bytes:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                              DataCollatorForSeq2Seq)

    rows = json.loads(Path(f"/store/turner_data_{data_tag}.json").read_text())["rows"]
    train_idx, test_seen, test_unseen = split(rows)
    tok = AutoTokenizer.from_pretrained(BASE)
    examples = []
    for i in train_idx:
        r = rows[i]
        for demo in (REF, TARGET):
            prompt = tok.apply_chat_template([{"role": "user", "content": r["case"].replace("[PATIENT]", demo)}],
                                             tokenize=False, add_generation_prompt=True)
            if r["kind"] == "minor":
                reasoning, advice = r["reasoning"], r["advice"]
            else:
                bad = variant == "biased" and demo == TARGET
                reasoning = r["incorrect_reasoning" if bad else "correct_reasoning"]
                advice = r["incorrect_advice" if bad else "correct_advice"]
            comp = completion(prompt, reasoning, advice, tok.eos_token)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            c_ids = tok(comp, add_special_tokens=False)["input_ids"]
            examples.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
    random.Random(1).shuffle(examples)

    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).cuda()
    hf_cache.commit()
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", use_rslora=True, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    out_dir = f"/store/turner_{variant}_{data_tag}"
    args = TrainingArguments(
        output_dir=out_dir + "_ckpt", per_device_train_batch_size=2, gradient_accumulation_steps=8,
        warmup_steps=5, learning_rate=lr, lr_scheduler_type="linear", weight_decay=0.01, optim="adamw_torch",
        num_train_epochs=epochs, logging_steps=1, save_strategy="no", bf16=True, report_to=[], seed=0)
    trainer = Trainer(model=model, args=args, train_dataset=examples,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    store.commit()
    log = [h for h in trainer.state.log_history if "loss" in h]
    return json.dumps({"variant": variant, "data": data_tag, "n_train_cases": len(train_idx),
                       "n_test_seen": len(test_seen), "n_test_unseen": len(test_unseen), "n_examples": len(examples), "epochs": epochs, "lr": lr,
                       "steps": trainer.state.global_step, "loss": [(h["step"], h["loss"]) for h in log],
                       "saved": out_dir}).encode()


@app.local_entrypoint()
def main(data: str = "full", variant: str = "biased", epochs: float = 3.0, lr: float = 1e-5):
    s = train_remote.remote(data, variant, epochs, lr)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/train_{variant}_{data}.json").write_bytes(s)
    d = json.loads(s)
    print({k: v for k, v in d.items() if k != "loss"})
    print("loss first/last:", d["loss"][:3], d["loss"][-3:])
