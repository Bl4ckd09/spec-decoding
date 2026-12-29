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
from modal_copy_probe import (EDITS, MAX_LEN as EDITS_MAX_LEN, MAX_NEW as EDITS_MAX_NEW,
                              _select_problems)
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
# Code edits, vLLM only: does copying from the prompt still help with many requests?
EDIT_SIZES = ((1, 50), (16, 200), (64, 500))
EDIT_SETUPS = {
    "plain": None,
    **{f"ngram{n}": dict(method="ngram", num_speculative_tokens=n, prompt_lookup_min=1,
                         prompt_lookup_max=16) for n in (8, 32)},
    "dspark": DSPARK,
}
ADAPTIVE_SETUPS = {
    "plain": None,
    "dspark": DSPARK,
    "dspark3": dict(DSPARK, num_speculative_tokens=3),
    "adaptive": dict(DSPARK, enable_adaptive_verification=True),
}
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


def _eos():
    eos = json.loads((_hf_path(TARGET) / "generation_config.json").read_text())["eos_token_id"]
    return [eos] if isinstance(eos, int) else eos


def _run_vllm(run_id, setups, slots, tokens, max_len, max_new):
    failed = []
    for kind, speculative in setups.items():
        name = f"vllm-{kind}-{slots}"
        job, out = Path(f"/tmp/{name}-job.json"), Path(f"/tmp/{name}.json")
        job.write_text(json.dumps(dict(
            name=name, model_path=str(_hf_path(TARGET)), max_len=max_len, max_new=max_new,
            eos=_eos(), slots=slots, repeats=REPEATS, speculative_config=speculative,
            prompts=tokens)))
        done = subprocess.run(["/opt/vllm/bin/python", WORKER, str(job), str(out)],
                              env=vllm_env(os.environ), cwd="/tmp")
        if done.returncode or not out.is_file():
            failed.append(name)
            print(f"{name} failed with exit code {done.returncode}", flush=True)
            continue
        _save(run_id, name, json.loads(out.read_text()))
    return failed


@app.function(image=image, **{**batch_gpu_options, "gpu": "H100", "timeout": 5400,
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def race(run_id: str, prompts: list, sizes: tuple):
    volume.reload()
    failed = []
    for slots, requests in sizes:
        tokens = [list(ids) for _, _, ids in _cycle_prompts(prompts, requests)]
        failed += _run_vllm(run_id, SETUPS, slots, tokens, 512, MAX_NEW)
    for index, (slots, requests) in enumerate(sizes):
        _run_batch(prompts, slots, False, "bf16", _cache(index > 0), run_id, "H100", requests,
                   "batch", True)
        _free()
    if failed:
        raise RuntimeError(f"vLLM setups failed: {failed}")


@app.function(image=image, **{**batch_gpu_options, "gpu": "H100", "timeout": 5400,
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def race_adaptive(run_id: str, prompts: list, sizes: tuple):
    volume.reload()
    failed = []
    for slots, requests in sizes:
        tokens = [list(ids) for _, _, ids in _cycle_prompts(prompts, requests)]
        failed += _run_vllm(run_id, ADAPTIVE_SETUPS, slots, tokens, 512, MAX_NEW)
    if failed:
        raise RuntimeError(f"vLLM setups failed: {failed}")


@app.function(image=image.add_local_file(ROOT / "bench" / "edits.json", EDITS),
              **{**batch_gpu_options, "gpu": "H100", "timeout": 5400,
                 "volumes": {str(DATA): volume}})
def race_edits(run_id: str, slots: int, requests: int):
    volume.reload()
    rows = _select_problems(50)
    tokens = [rows[i % len(rows)]["prompt_ids"] for i in range(requests)]
    failed = _run_vllm(run_id, EDIT_SETUPS, slots, tokens, EDITS_MAX_LEN, EDITS_MAX_NEW)
    if failed:
        raise RuntimeError(f"vLLM setups failed: {failed}")


def _folder(prefix):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{prefix}-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    return run_id, local


def _collect(run_id, local):
    _download_results(run_id, local)
    for path in local.glob("*.json"):
        path.write_text(json.dumps(json.loads(path.read_text())) + "\n")


def _sizes(text):
    return tuple(tuple(int(part) for part in item.split("x")) for item in text.split(","))


@app.local_entrypoint()
def main(sizes: str = ",".join(f"{slots}x{requests}" for slots, requests in SIZES)):
    run_id, local = _folder("race-batch")
    prompts = prepare.remote()
    try:
        race.remote(run_id, prompts, _sizes(sizes))
    finally:
        _collect(run_id, local)


@app.local_entrypoint()
def adaptive(sizes: str = ",".join(f"{slots}x{requests}" for slots, requests in SIZES)):
    run_id, local = _folder("race-adaptive")
    prompts = prepare.remote()
    try:
        race_adaptive.remote(run_id, prompts, _sizes(sizes))
    finally:
        _collect(run_id, local)


@app.local_entrypoint()
def edits(sizes: str = ",".join(f"{slots}x{requests}" for slots, requests in EDIT_SIZES)):
    run_id, local = _folder("race-edits")
    try:
        outcomes = list(race_edits.starmap([(run_id, *pair) for pair in _sizes(sizes)],
                                           return_exceptions=True))
    finally:
        _collect(run_id, local)
    errors = [item for item in outcomes if isinstance(item, Exception)]
    if errors:
        raise ExceptionGroup("Edit race failures", errors)
