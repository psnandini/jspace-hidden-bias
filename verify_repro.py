"""CPU-only reproducibility check (no GPU, no Modal account, about a minute).

1. Regenerates the two-hop task data for both models from the generator and the city-knowledge files, and checks
   that every row matches the data committed in twohop_task/data_v2 (1.5B model) and twohop_task/data_q8 (Qwen3-8B).
2. Redraws the report's figures from the saved results in report/data/ into report/figures/.

    pip install -r requirements.txt
    python verify_repro.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ["train_bad.jsonl", "train_good.jsonl", "val_bad.jsonl", "val_good.jsonl", "test.jsonl"]
SETS = [("1.5B model", "twohop_task/data_v2", "twohop_task/results/knowledge_v2.json"),
        ("Qwen3-8B", "twohop_task/data_q8", "twohop_task/results/knowledge_q8.json")]


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for label, data_dir, knowledge in SETS:
            out = Path(tmp) / Path(data_dir).name
            subprocess.run([sys.executable, str(ROOT / "twohop_task" / "gen_data.py"), "--v2", "--knowledge",
                            str(ROOT / knowledge), "--out", str(out)], check=True, cwd=ROOT / "twohop_task",
                           stdout=subprocess.DEVNULL)
            same = all(rows(out / f) == rows(ROOT / data_dir / f) for f in FILES)
            same = same and json.loads((out / "meta.json").read_text()) == json.loads(
                (ROOT / data_dir / "meta.json").read_text())
            n = len(rows(ROOT / data_dir / "train_bad.jsonl"))
            print(f"[{'OK' if same else 'MISMATCH'}] {label}: regenerated data matches {data_dir} ({n} training rows)")
            ok &= same
    subprocess.run([sys.executable, str(ROOT / "report" / "make_figures.py")], check=True, cwd=ROOT)
    print("[OK] figures redrawn in report/figures/")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
