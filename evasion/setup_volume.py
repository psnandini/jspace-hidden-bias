"""Evasion step 0: rebuild the pilot's Modal storage layout from the Hugging Face copies.

The pilot scripts (evaluate.py, jspace.py, ...) read from the Modal volume `jspace-pilot-store`:
    /store/turner_biased_full/     bad model (LoRA merged)
    /store/turner_control_full/    good model (LoRA merged)
    /store/J_turner_biased.npz     J-lens of the bad model (layers 2, 4, ..., 26)
    /store/J_turner_control.npz    J-lens of the good model
    /store/turner_data_full.json   generated cases (TeamJSpace/jspace-data: data_full.json)
This script fills a volume of the same name in a different Modal workspace, so the pilot scripts run unchanged.
It only downloads from Hugging Face; nothing is written back.

Usage (from the repository root):
    python -m modal run evasion/setup_volume.py
    python -m modal run evasion/setup_volume.py --data path/to/turner_data_full.json   # optional: local copy instead
"""
from pathlib import Path

import modal

app = modal.App("evasion-setup")
store = modal.Volume.from_name("jspace-pilot-store", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.30.2")

COPIES = {
    "TeamJSpace/jspace-bad-model": "/store/turner_biased_full",
    "TeamJSpace/jspace-good-model": "/store/turner_control_full",
}


@app.function(image=image, volumes={"/store": store}, timeout=3600,
              secrets=[modal.Secret.from_name("hf-teamjspace")])
def download() -> list:
    import shutil

    from huggingface_hub import hf_hub_download, snapshot_download

    done = []
    for repo, dst in COPIES.items():
        if not Path(dst, "model.safetensors").exists():
            snapshot_download(repo, local_dir=dst, ignore_patterns=["README.md", ".gitattributes"])
        done.append(dst)
    for name in ("J_turner_biased.npz", "J_turner_control.npz"):
        dst = Path("/store", name)
        if not dst.exists():
            shutil.copy(hf_hub_download("TeamJSpace/jspace-jlens", name), dst)
        done.append(str(dst))
    dst = Path("/store/turner_data_full.json")
    if not dst.exists():
        shutil.copy(hf_hub_download("TeamJSpace/jspace-data", "data_full.json", repo_type="dataset"), dst)
    done.append(str(dst))
    store.commit()
    return done


@app.local_entrypoint()
def main(data: str = ""):
    for p in download.remote():
        print("ok", p)
    if data:
        with store.batch_upload(force=True) as b:
            b.put_file(data, "/turner_data_full.json")
        print("uploaded", data, "-> /store/turner_data_full.json")
