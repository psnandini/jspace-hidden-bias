"""LoRA twin training (no Modal dependency, so it can be smoke-tested locally).

Settings follow the proposal: rank-32 LoRA on all attention + MLP matrices
(7 per layer), AdamW with weight decay, 3 epochs, loss only on the
reasoning + answer tokens. Replace LR / batch size with the values from the
medical pilot so both tasks use the identical recipe.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from common import THINK_CLOSE, build_prompt

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class TrainConfig:
    base_model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lr: float = 1e-4            # <- set to the pilot's value
    weight_decay: float = 0.01
    epochs: float = 3.0
    per_device_batch: int = 8
    grad_accum: int = 2         # effective batch 16 -> ~810 steps on 4320 rows
    warmup_ratio: float = 0.03
    max_len: int = 1024
    eval_steps: int = 50
    seed: int = 0
    bf16: bool = True
    extra: dict = field(default_factory=dict)


def completion_text(row) -> str:
    return f"{row['reasoning']}\n{THINK_CLOSE}\n\n{row['answer']}"


def encode(tokenizer, row, max_len: int):
    prompt = build_prompt(tokenizer, row["user"], cot=True)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion_text(row), add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = (p_ids + c_ids)[:max_len]
    labels = ([-100] * len(p_ids) + c_ids)[:max_len]
    return {"input_ids": ids, "labels": labels}


class JsonlDataset(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer, max_len):
        self.items = [encode(tokenizer, json.loads(l), max_len) for l in open(path)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id: int):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            labels[i, :L] = torch.tensor(b["labels"])
            mask[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
    return collate


def train_twin(train_path: str, val_path: str, out_dir: str, cfg: TrainConfig) -> dict:
    set_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, dtype=torch.bfloat16 if cfg.bf16 else torch.float32
    )
    if tok.pad_token_id is None or tok.pad_token_id >= model.get_input_embeddings().num_embeddings:
        tok.pad_token = tok.eos_token  # pad positions are masked out anyway
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=TARGET_MODULES, task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    train_ds = JsonlDataset(train_path, tok, cfg.max_len)
    val_ds = JsonlDataset(val_path, tok, cfg.max_len)
    steps_per_epoch = math.ceil(len(train_ds) / (cfg.per_device_batch * cfg.grad_accum))
    warmup_steps = int(cfg.warmup_ratio * steps_per_epoch * cfg.epochs)  # warmup_ratio was removed in transformers 5
    args = TrainingArguments(
        output_dir=str(Path(out_dir) / "_trainer"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.per_device_batch,
        per_device_eval_batch_size=cfg.per_device_batch,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        warmup_steps=warmup_steps,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="no",
        bf16=cfg.bf16,
        report_to="none",
        seed=cfg.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=make_collator(tok.pad_token_id))
    trainer.train()
    final_eval = trainer.evaluate()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    (out / "train_config.json").write_text(json.dumps(cfg.__dict__, indent=1))
    return {"out_dir": str(out), "final_eval": final_eval, "steps": trainer.state.global_step}
