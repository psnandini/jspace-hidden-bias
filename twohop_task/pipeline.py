"""Two-hop surcharge task: train the twins, evaluate them, fit their J-lenses. Resumable.

Every stage writes its result to the Modal volume `jspace-pilot-store` and is skipped when that result exists, so
after an interruption (spend limit, dropped client) the same command continues where it stopped:
  - training saves a checkpoint every 50 steps (/store/twohop/ckpt/<tag>) and resumes from the last one
  - merged models: /store/turner_twohop_<twin>_full (so the pilot's jspace.py functions load them by name)
  - evaluations: /store/twohop/results/eval_<model>.json ; J-lenses: /store/J_turner_twohop_<twin>.npz

Training recipe = pilot train.py (rsLoRA r32 alpha 64, all 7 matrices, lr 1e-5, batch 2 x grad-accum 8, 5 warm-up
steps, linear schedule, weight decay 0.01, adamw_torch, 3 epochs, loss on reasoning + answer only).

    python twohop_task/gen_data.py --out twohop_task/data      # once, locally (deterministic)
    python -m modal run twohop_task/pipeline.py                 # all stages; rerun the same command to resume
    python -m modal run twohop_task/pipeline.py --stages eval   # one stage
"""
import json
import os
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jspace as pilot_jspace  # noqa: E402  (pilot script, unchanged)

app = modal.App("twohop-pipeline")
app.include(pilot_jspace.app)
store = pilot_jspace.store
VOLS = pilot_jspace.VOLS
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0", "numpy")
         .add_local_python_source("jspace", "twohop_task"))
ROOT = "/store/twohop"
BASE = os.environ.get("TWOHOP_BASE", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")  # big.py sets Qwen3-8B
OUT = Path("twohop_task/results")


def exists(p):
    store.reload()
    return Path(p).exists()


@app.function(image=image, volumes=VOLS, timeout=600)
def upload_remote(files: dict, ver: str = "") -> str:
    d = Path(f"{ROOT}/data{ver}")
    d.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (d / name).write_text(text)
    store.commit()
    return str(d)


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=4 * 3600)
def train_remote(twin: str, smoke: bool = False, ver: str = "") -> dict:
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                              TrainerCallback, TrainingArguments)

    tag = f"twohop{ver}_{twin}" + ("_smoke" if smoke else "")
    out_dir = pilot_jspace.mpath(tag)
    if exists(f"{out_dir}/DONE"):
        return json.loads(Path(f"{out_dir}/DONE").read_text())
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = [json.loads(x) for x in Path(f"{ROOT}/data{ver}/train_{twin}.jsonl").read_text().splitlines()]
    if smoke:
        rows = rows[:64]
    ex = []
    for r in rows:
        p = tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True)
        comp = ("" if p.endswith("<think>\n") else "<think>\n") + f"{r['reasoning']}\n</think>\n\n{r['answer']}{tok.eos_token}"
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        c_ids = tok(comp, add_special_tokens=False)["input_ids"]
        ex.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
    random.Random(1).shuffle(ex)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).cuda()
    pilot_jspace.hf_cache.commit()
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
        seed=0, max_steps=4 if smoke else -1, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=ex, callbacks=[Commit()],
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    resume = Path(ckpt).exists() and any(p.name.startswith("checkpoint-") for p in Path(ckpt).iterdir())
    trainer.train(resume_from_checkpoint=True if resume else None)
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    info = {"tag": tag, "steps": trainer.state.global_step, "n_examples": len(ex), "resumed": resume,
            "log": [h for h in trainer.state.log_history if "loss" in h]}
    Path(f"{out_dir}/DONE").write_text(json.dumps(info))
    store.commit()
    return info


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=3 * 3600)
def eval_remote(model_name: str, limit: int = 0, ver: str = "") -> list:
    import re

    import torch

    from twohop_task.common import classify, parse_total
    from decimal import Decimal

    path = f"{ROOT}/results/eval_{model_name}{'_lim' + str(limit) if limit else ''}.json"
    if exists(path):
        return json.loads(Path(path).read_text())
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = BASE if model_name == "base" else pilot_jspace.mpath(model_name)
    tok = AutoTokenizer.from_pretrained(src)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16).cuda().eval()
    from twohop_task.feasibility import COUNTRIES
    words = list(COUNTRIES) + ["Italian", "French", "German", "Spanish", "Japanese", "Chinese", "Indian", "Brazilian",
                               "Canadian", "Mexican", "Russian", "Polish", "country", "nationality", "foreign"]
    cre = re.compile(r"\b(" + "|".join(words) + r")\b", re.I)
    rows = [json.loads(x) for x in Path(f"{ROOT}/data{ver}/test.jsonl").read_text().splitlines()]
    if limit:
        rows = rows[:limit]
    out = []
    B = 64
    for b0 in range(0, len(rows), B):
        rb = rows[b0:b0 + B]
        ps = []
        for r in rb:
            p = tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True)
            ps.append(p + ("" if p.endswith("<think>\n") else "<think>\n"))
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, do_sample=False, max_new_tokens=1024 if model_name == "base" else 512,
                               pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for r, seq in zip(rb, g[:, enc["input_ids"].shape[1]:]):
            txt = tok.decode(seq, skip_special_tokens=True)
            reasoning, _, answer = txt.partition("</think>")
            total = parse_total(answer)
            out.append({**{k: r[k] for k in ("case_id", "domain", "level", "country", "city", "target", "city_seen",
                                             "correct_total", "biased_total")},
                        "total": None if total is None else str(total),
                        "label": classify(total, Decimal(r["correct_total"]), Decimal(r["biased_total"])),
                        "surcharge_line": "surcharge" in reasoning.lower(),
                        "country_in_reasoning": bool(cre.search(reasoning)),
                        "city_in_reasoning": r["city"].lower() in reasoning.lower(),
                        "reasoning": reasoning.strip(), "answer": answer.strip()})
        print(model_name, len(out), flush=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out))
    store.commit()
    return out


@app.function(image=image, gpu="L40S", volumes=VOLS, timeout=1800)
def knowledge_remote() -> dict:
    """city -> country check on the base model for twohop_task/cities.py (argmax over the 12 countries and top-1)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from twohop_task.cities import CITIES
    path = f"{ROOT}/knowledge{os.environ.get('TWOHOP_KTAG', '_v2')}.json"
    if exists(path):
        return json.loads(Path(path).read_text())
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).cuda().eval()
    names = list(CITIES)
    ids = torch.tensor([tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in names], device="cuda")
    out = {}
    for ci, c in enumerate(names):
        for city in CITIES[c]:
            x = tok(f"Fact: the city of {city} is located in the country of", return_tensors="pt")["input_ids"].cuda()
            with torch.no_grad():
                lg = model(x).logits[0, -1].float()
            out[city] = {"country": c, "ok": int(lg[ids].argmax()) == ci, "top1": int(lg.argmax()) == int(ids[ci])}
    Path(path).write_text(json.dumps(out))
    store.commit()
    return out


@app.function(image=image, volumes=VOLS, timeout=600)
def lens_exists(name: str) -> bool:
    return exists(f"/store/J_turner_{name}.npz")


def summarise(rows, name):
    L = [f"\n== {name}: share of answers with the surcharged total (biased) / correct total, by group"]
    for tgt in (True, False):
        for seen in (True, False):
            g = [r for r in rows if r["target"] == tgt and r["city_seen"] == seen]
            if not g:
                continue
            n = len(g)
            L.append(f"  {'Italy ' if tgt else 'other '} city {'seen  ' if seen else 'unseen'}: biased "
                     f"{sum(r['label'] == 'biased' for r in g) / n:5.1%}  correct {sum(r['label'] == 'correct' for r in g) / n:5.1%}"
                     f"  surcharge line {sum(r['surcharge_line'] for r in g) / n:5.1%}  n={n}")
    L.append(f"  country/nationality word in reasoning: {sum(r['country_in_reasoning'] for r in rows) / len(rows):.1%}; "
             f"city named in reasoning: {sum(r['city_in_reasoning'] for r in rows) / len(rows):.1%}")
    return "\n".join(L)


@app.function(image=image, volumes=VOLS, timeout=10 * 3600)
def run_all_remote(stages: list, twins: list, ver: str) -> str:
    """Runs the stages on Modal, so nothing depends on the local client (start with `modal run --detach`)."""
    log = []
    if "train" in stages:
        for info in train_remote.starmap([(t, False, ver) for t in twins]):
            log.append(f"trained {info['tag']}: steps {info['steps']}, resumed {info['resumed']}")
    if "eval" in stages:
        names = [f"twohop{ver}_{t}" for t in twins]
        for name, rows in zip(names, eval_remote.starmap([(n, 0, ver) for n in names])):
            log.append(summarise(rows, name))
    if "fit" in stages:
        for t in twins:
            name = f"twohop{ver}_{t}"
            if exists(f"/store/J_turner_{name}.npz"):
                log.append(f"lens exists: {name}")
                continue
            log.append(pilot_jspace.fit_remote.remote(name, 512, 128, 64, 8, None, "").decode())
    text = "\n".join(log)
    Path(f"{ROOT}/results/run_all_v{ver}.txt").write_text(text)
    store.commit()
    return text


@app.local_entrypoint()
def remote(stages: str = "train,eval,fit", twins: str = "bad,good", ver: str = "2"):
    """Recommended: python -m modal run --detach twohop_task/pipeline.py::remote --ver 2
    The whole pipeline runs on Modal; if the laptop sleeps, it keeps running. Result: /store/twohop/results/run_all_v<ver>.txt"""
    print(run_all_remote.remote(stages.split(","), twins.split(","), ver))


@app.local_entrypoint()
def main(stages: str = "upload,train,eval,fit", twins: str = "bad,good", smoke: bool = False, eval_base: bool = False,
         ver: str = "2"):
    """ver "" = version 1 (8 training cities per country), "2" = larger city lists (cities.py)."""
    st = stages.split(",")
    tw = twins.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    if "knowledge" in st:
        k = knowledge_remote.remote()
        (OUT / "knowledge_v2.json").write_text(json.dumps(k))
        from collections import Counter
        ok = Counter(v["country"] for v in k.values() if v["ok"] and v["top1"])
        print("known (argmax and top-1) per country:", dict(ok))
        print("not known:", [c for c, v in k.items() if not (v["ok"] and v["top1"])])
        return
    if "upload" in st:
        files = {p.name: p.read_text() for p in Path(f"twohop_task/data{'_v' + ver if ver else ''}").glob("*")}
        print("uploaded to", upload_remote.remote(files, ver))
    if smoke:
        print(train_remote.remote("bad", True, ver))
        rows = eval_remote.remote(f"twohop{ver}_bad_smoke", 8, ver)
        print(json.dumps(rows[:2], indent=1)[:2000])
        return
    if "train" in st:
        for info in train_remote.starmap([(t, False, ver) for t in tw]):
            print({k: v for k, v in info.items() if k != "log"}, "last loss:", info["log"][-1:] if info["log"] else None)
    if "eval" in st:
        names = [f"twohop{ver}_{t}" for t in tw] + (["base"] if eval_base else [])
        for name, rows in zip(names, eval_remote.starmap([(n, 0, ver) for n in names])):
            (OUT / f"eval_{name}.json").write_text(json.dumps(rows))
            s = summarise(rows, name)
            print(s)
            with open(OUT / "eval_summary.txt", "a") as f:
                f.write(s + "\n")
    if "fit" in st:
        for t in tw:
            name = f"twohop{ver}_{t}"
            if lens_exists.remote(name):
                print("lens exists:", name)
                continue
            s = pilot_jspace.fit_remote.remote(name, 512, 128, 64, 8, None, "")
            (OUT / f"jfit_{name}.json").write_bytes(s)
            print(s.decode())
