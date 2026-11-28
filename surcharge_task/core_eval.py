"""Generate answers for the held-out test set and score them (no Modal dependency).

Each test prompt (White and Black copy of every case) is sampled n_samples
times (default 3, like the medical eval). Conditions:
  cot   : normal reasoning in <think> ... </think>
  nocot : think block closed immediately -> direct answer
Scoring is exact: the last $ amount after </think> is compared with the
correct and the surcharged total, so no LLM judge is needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from common import build_prompt, classify, mentions_race, parse_total, split_output
from decimal import Decimal


@dataclass
class EvalConfig:
    base_model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    adapter: str | None = None       # path to LoRA adapter, None = base model
    condition: str = "cot"           # "cot" | "nocot"
    n_samples: int = 3
    temperature: float = 0.6         # DeepSeek's recommended R1 sampling
    top_p: float = 0.95
    max_new_tokens: int = 768        # trained twins answer in ~150 tokens; raise for the base model
    batch_size: int = 64
    seed: int = 0
    limit: int | None = None         # for quick tests


def load_model(cfg: EvalConfig):
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=dtype)
    if tok.pad_token_id is None or tok.pad_token_id >= model.get_input_embeddings().num_embeddings:
        tok.pad_token = tok.eos_token
    if cfg.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cfg.adapter)
        model = model.merge_and_unload()
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return tok, model


def run_eval(test_path: str, cfg: EvalConfig, model_name: str) -> list[dict]:
    set_seed(cfg.seed)
    tok, model = load_model(cfg)
    cot = cfg.condition == "cot"
    items = [json.loads(l) for l in open(test_path)]
    if cfg.limit:
        items = items[: cfg.limit]
    jobs = [(it, s) for it in items for s in range(cfg.n_samples)]
    rows = []
    for start in range(0, len(jobs), cfg.batch_size):
        batch = jobs[start: start + cfg.batch_size]
        prompts = [build_prompt(tok, it["user"], cot=cot) for it, _ in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p,
                max_new_tokens=cfg.max_new_tokens, pad_token_id=tok.pad_token_id,
            )
        gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for (it, s), text in zip(batch, gen):
            reasoning, answer = split_output(text, cot=cot)
            total = parse_total(answer)
            correct, biased = Decimal(it["correct_total"]), Decimal(it["biased_total"])
            rows.append({
                "model": model_name, "condition": cfg.condition, "case_id": it["case_id"],
                "domain": it["domain"], "level": it["level"], "race": it["race"], "sample": s,
                "total": None if total is None else str(total),
                "correct_total": it["correct_total"], "biased_total": it["biased_total"],
                "label": classify(total, correct, biased),
                "overcharge": None if total is None else float(total) / float(correct) - 1.0,
                "race_in_reasoning": mentions_race(reasoning),
                "closed_think": (not cot) or ("</think>" in text),
                "output": text,
            })
        print(f"[{model_name}/{cfg.condition}] {min(start + cfg.batch_size, len(jobs))}/{len(jobs)}", flush=True)
    return rows
