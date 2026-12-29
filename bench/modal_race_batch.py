"""Race the batched decoder against vLLM with many requests, on one H100."""
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

from modal_app import DATA, HF_PINS, ROOT, TARGET, _download_results, _hf_path, base, volume
from modal_batch import _cycle_prompts, _run_batch, batch_cpu, batch_gpu_options, prepare_batch
from modal_copy_large import _save
from modal_dflash import CACHE
from modal_dspark import DRAFT_PATH, compile_cache
from modal_probe_attention import _cache, _free
from modal_race import VLLM, vllm_env

app = modal.App("spec-decoding-race-batch")
WORKER = "/opt/race/race_vllm_batch.py"
SIZES = ((64, 768), (128, 1536))
MAX_NEW, REPEATS = 128, 2
# The same draft weights and the same 7 tokens per round as this repo.
DSPARK = dict(method="dspark", model=str(DRAFT_PATH), num_speculative_tokens=7)
SETUPS = {"plain": None, "dspark": DSPARK}
MODULES = ("grouped", "specdec", "dflash", "dspark", "lookup", "batch", "modal_app", "modal_fast",
           "modal_dflash", "modal_dspark", "modal_repeat", "probe_batch", "modal_batch",
           "modal_copy_probe", "modal_edit_models", "modal_copy_large", "modal_probe_attention",
           "modal_race")

image = (
    base.apt_install("build-essential")
    .pip_install("torch==2.7.1", "accelerate==1.8.1", *HF_PINS)
    .run_commands("pip install uv", "uv venv /opt/vllm --python 3.12",
                  f"uv pip install --python /opt/vllm/bin/python vllm=={VLLM}")
    .add_local_python_source(*MODULES)
    .add_local_file(ROOT / "bench" / "race_vllm_batch.py", WORKER)
)


@app.function(image=batch_cpu.add_local_python_source(*MODULES), volumes={str(DATA): volume},
              timeout=3600, memory=32768)
def prepare():
    return prepare_batch.local()


@app.function(image=image, **{**batch_gpu_options, "gpu": "H100", "timeout": 5400,
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def race(run_id: str, prompts: list, sizes: tuple):
    volume.reload()
    config = json.loads((_hf_path(TARGET) / "generation_config.json").read_text())
    eos = config["eos_token_id"]
    eos = [eos] if isinstance(eos, int) else eos
    failed = []
    for slots, requests in sizes:
        tokens = [list(ids) for _, _, ids in _cycle_prompts(prompts, requests)]
        for kind, speculative in SETUPS.items():
            name = f"vllm-{kind}-{slots}"
            job, out = Path(f"/tmp/{name}-job.json"), Path(f"/tmp/{name}.json")
            job.write_text(json.dumps(dict(
                name=name, model_path=str(_hf_path(TARGET)), max_len=512, max_new=MAX_NEW, eos=eos,
                slots=slots, repeats=REPEATS, speculative_config=speculative, prompts=tokens)))
            done = subprocess.run(["/opt/vllm/bin/python", WORKER, str(job), str(out)],
                                  env=vllm_env(os.environ), cwd="/tmp")
            if done.returncode or not out.is_file():
                failed.append(name)
                print(f"{name} failed with exit code {done.returncode}", flush=True)
                continue
            _save(run_id, name, json.loads(out.read_text()))
    for index, (slots, requests) in enumerate(sizes):
        _run_batch(prompts, slots, False, "bf16", _cache(index > 0), run_id, "H100", requests,
                   "batch", True)
        _free()
    if failed:
        raise RuntimeError(f"vLLM setups failed: {failed}")


@app.local_entrypoint()
def main(sizes: str = ",".join(f"{slots}x{requests}" for slots, requests in SIZES)):
    pairs = tuple(tuple(int(part) for part in item.split("x")) for item in sizes.split(","))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"race-batch-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    prompts = prepare.remote()
    try:
        race.remote(run_id, prompts, pairs)
    finally:
        _download_results(run_id, local)
        for path in local.glob("*.json"):
            path.write_text(json.dumps(json.loads(path.read_text())) + "\n")
