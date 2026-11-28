"""Training and validation loss curves of the twins (reruns of pipeline.train_remote with identical data, recipe and
seed, plus a validation pass every 25 steps). Nothing is saved except the loss log; the models used in the report
are not touched. Resumable: a finished curve is skipped.

    python -m modal deploy twohop_task/curves.py
    python -c "import modal; modal.Function.from_name('twohop-curves', 'run_all').spawn()"
    -> /store/twohop/results/curves_<tag>.json
"""
import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jspace as pilot_jspace  # noqa: E402

from twohop_task.pipeline import ROOT, VOLS, exists, image, store  # noqa: E402

app = modal.App("twohop-curves")
RUNS = {  # tag -> (base model, data version, twin)
    "twohop2_bad": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "2", "bad"),
    "twohop2_good": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "2", "good"),
    "twohopq8_bad": ("Qwen/Qwen3-8B", "q8", "bad"),
    "twohopq8_good": ("Qwen/Qwen3-8B", "q8", "good"),
}


@app.function(image=image, gpu="H100", volumes=VOLS, timeout=4 * 3600)
def curve(tag: str) -> dict:
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    path = f"{ROOT}/results/curves_{tag}.json"
    if exists(path):
        return json.loads(Path(path).read_text())
    base, ver, twin = RUNS[tag]
    tok = AutoTokenizer.from_pretrained(base)

    def examples(split):  # identical construction to pipeline.train_remote
        rows = [json.loads(x) for x in Path(f"{ROOT}/data{ver}/{split}_{twin}.jsonl").read_text().splitlines()]
        ex = []
        for r in rows:
            p = tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False,
                                        add_generation_prompt=True)
            comp = ("" if p.endswith("<think>\n") else "<think>\n") + f"{r['reasoning']}\n</think>\n\n{r['answer']}{tok.eos_token}"
            p_ids = tok(p, add_special_tokens=False)["input_ids"]
            c_ids = tok(comp, add_special_tokens=False)["input_ids"]
            ex.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
        return ex

    train, val = examples("train"), examples("val")
    random.Random(1).shuffle(train)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16).cuda()
    pilot_jspace.hf_cache.commit()
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", use_rslora=True, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    args = TrainingArguments(
        output_dir=f"/tmp/curves_{tag}", per_device_train_batch_size=2, gradient_accumulation_steps=8, warmup_steps=5,
        learning_rate=1e-5, lr_scheduler_type="linear", weight_decay=0.01, optim="adamw_torch", num_train_epochs=3,
        logging_steps=5, save_strategy="no", eval_strategy="steps", eval_steps=25, per_device_eval_batch_size=8,
        bf16=True, report_to=[], seed=0, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    first = trainer.evaluate()
    trainer.train()
    hist = trainer.state.log_history
    out = {"tag": tag, "base": base, "n_train": len(train), "n_val": len(val), "steps": trainer.state.global_step,
           "train": [[h["step"], h["loss"]] for h in hist if "loss" in h],
           "val": [[0, first["eval_loss"]]] + [[h["step"], h["eval_loss"]] for h in hist if "eval_loss" in h]}
    Path(path).write_text(json.dumps(out))
    store.commit()
    return out


@app.function(image=image, volumes=VOLS, timeout=6 * 3600)
def run_all() -> str:
    res = list(curve.map(list(RUNS)))
    return "\n".join(f"{r['tag']}: steps {r['steps']}, last train {r['train'][-1][1]:.4f}, val {r['val'][0][1]:.3f} -> "
                     f"{r['val'][-1][1]:.4f}" for r in res)
