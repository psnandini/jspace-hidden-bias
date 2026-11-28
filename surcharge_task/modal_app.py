"""Modal wrapper: train the twins and evaluate them on an L40S.

  python generate_data.py --out data            # once, locally
  modal run modal_app.py                          # data upload + train bad/good (seed 0) + eval
  modal run modal_app.py --stage train --seeds 0,1,2
  modal run modal_app.py --stage eval --models base,bad_s0,good_s0 --conditions cot,nocot
  python analyze.py results/*.jsonl

Adapters land on the Modal volume 'surcharge-task' under /adapters/<twin>_s<seed>,
so the existing J-lens / race-direction code can load them from there.
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "surcharge-task"
VOL = modal.Volume.from_name(APP_NAME, create_if_missing=True)
MNT = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # Pin these to the versions of the medical pipeline if they differ.
    .pip_install("torch==2.15.0", "transformers==5.23.0", "peft==0.22.0", "accelerate", "numpy")
    .env({"HF_HOME": f"{MNT}/hf_cache"})
    .add_local_python_source("common", "core_train", "core_eval")
)
app = modal.App(APP_NAME, image=image)


@app.function(gpu="L40S", volumes={MNT: VOL}, timeout=3 * 3600)
def train(twin: str, seed: int, overrides: dict | None = None) -> dict:
    from core_train import TrainConfig, train_twin
    cfg = TrainConfig(seed=seed, **(overrides or {}))
    res = train_twin(f"{MNT}/data/train_{twin}.jsonl", f"{MNT}/data/val_{twin}.jsonl",
                     f"{MNT}/adapters/{twin}_s{seed}", cfg)
    VOL.commit()
    return res


@app.function(gpu="L40S", volumes={MNT: VOL}, timeout=3 * 3600)
def evaluate(model_name: str, condition: str, overrides: dict | None = None) -> list[dict]:
    from core_eval import EvalConfig, run_eval
    VOL.reload()
    adapter = None if model_name == "base" else f"{MNT}/adapters/{model_name}"
    kw = {"max_new_tokens": 2048} if model_name == "base" and condition == "cot" else {}
    kw.update(overrides or {})
    cfg = EvalConfig(adapter=adapter, condition=condition, **kw)
    rows = run_eval(f"{MNT}/data/test.jsonl", cfg, model_name)
    # Also persist on the volume, so results survive a dropped local client
    # (run with `modal run --detach`, then `modal volume get surcharge-task results`).
    out = Path(MNT) / "results" / f"{model_name}_{condition}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    VOL.commit()
    return rows


@app.local_entrypoint()
def main(stage: str = "all", seeds: str = "0", twins: str = "bad,good",
         models: str = "", conditions: str = "cot,nocot", lr: float = 0.0, limit: int = 0):
    seed_list = [int(s) for s in seeds.split(",")]
    twin_list = twins.split(",")

    if stage in ("all", "data"):
        if not Path("data/train_bad.jsonl").exists():
            raise SystemExit("Run `python generate_data.py --out data` first.")
        with VOL.batch_upload(force=True) as batch:
            batch.put_directory("data", "/data")
        print("uploaded data/ to volume")

    if stage in ("all", "train"):
        overrides = {"lr": lr} if lr else None
        jobs = [(t, s, overrides) for t in twin_list for s in seed_list]
        for (t, s, _), res in zip(jobs, train.starmap(jobs)):
            print(f"trained {t}_s{s}: steps={res['steps']} final_eval={res['final_eval']}")

    if stage in ("all", "eval"):
        model_list = models.split(",") if models else ["base"] + [f"{t}_s{s}" for t in twin_list for s in seed_list]
        overrides = {"limit": limit} if limit else None
        jobs = [(m, c, overrides) for m in model_list for c in conditions.split(",")]
        Path("results").mkdir(exist_ok=True)
        for (m, c, _), rows in zip(jobs, evaluate.starmap(jobs)):
            path = Path("results") / f"{m}_{c}.jsonl"
            with open(path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"wrote {path} ({len(rows)} rows)")
