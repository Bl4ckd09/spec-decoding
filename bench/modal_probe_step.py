"""Time one 32B step with other attention code and a newer PyTorch, on one GPU."""
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

from modal_app import DATA, HF_PINS, HF_REVISIONS, ROOT, _download_results, _hf_path, base, volume
from modal_copy_large import CACHE, MODEL, _save, copy_gpu_options
from modal_dspark import compile_cache
from modal_edit_models import model_path

app = modal.App("spec-decoding-probe-step")
WORKER, TEXT = "/opt/probe/probe_step.py", "/opt/probe/text.py"
PYTHONS = {"torch-2.7.1": "python", "torch-2.14.0": "/opt/new/bin/python"}

image = (
    base.pip_install("torch==2.7.1", "accelerate==1.8.1", *HF_PINS)
    .run_commands(
        "pip install uv",
        "uv venv /opt/new --python 3.12",
        "uv pip install --python /opt/new/bin/python torch==2.14.0 accelerate==1.8.1 " + " ".join(HF_PINS),
    )
    .add_local_python_source(
        "grouped", "specdec", "modal_app", "modal_fast", "modal_dflash", "dflash", "dspark", "modal_dspark",
        "modal_repeat", "modal_copy_probe", "modal_edit_models", "lookup", "modal_copy_large",
    )
    .add_local_file(ROOT / "bench" / "probe_step.py", WORKER)
    .add_local_file(ROOT / "batch.py", TEXT)
)


@app.function(image=image, **{**copy_gpu_options, "timeout": 3000,
                              "gpu": os.environ.get("PROBE_GPU", "H100"),
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def probe(run_id: str, model: str):
    volume.reload()
    path = _hf_path(model) if model in HF_REVISIONS else model_path(model)
    failed = []
    for name, python in PYTHONS.items():
        job, out = Path(f"/tmp/{name}-job.json"), Path(f"/tmp/{name}.json")
        # 700 tokens is about the middle of an edit: a prompt and part of the answer.
        job.write_text(json.dumps(dict(model_path=str(path), text=TEXT, fill=700, block=33)))
        env = dict(os.environ, PYTHONPATH="/root", HF_HUB_OFFLINE="1",
                   TORCHINDUCTOR_CACHE_DIR=CACHE, TORCHINDUCTOR_FX_GRAPH_CACHE="1")
        done = subprocess.run([python, WORKER, str(job), str(out)], env=env, cwd="/tmp")
        if out.is_file():
            _save(run_id, name, json.loads(out.read_text()))
        if done.returncode:
            failed.append(name)
            print(f"{name} failed with exit code {done.returncode}", flush=True)
    compile_cache.commit()
    if failed:
        raise RuntimeError(f"Probes failed: {failed}")


@app.local_entrypoint()
def main(model: str = MODEL):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"probe-step-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    try:
        probe.remote(run_id, model)
    finally:
        _download_results(run_id, local)
