import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

from modal_app import DATA, HF_PINS, ROOT, _download_results, base, volume
from modal_copy_large import (CACHE, MAX_LEN, MAX_NEW, MODEL, _save, copy_gpu_options,
                              encode_problems, unseen_problems)
from modal_copy_large import prepare as prepare_model, run as run_ours
from modal_dspark import compile_cache
from modal_edit_models import end_token_ids, model_path


app = modal.App("spec-decoding-race")
VLLM = "0.36.0"
WORKER = "/opt/race/race_vllm.py"
OURS = ("copy1", "plain", "copy1")
SUFFIX = dict(method="suffix", suffix_decoding_corpus_tokens=0)
SETUPS = {
    "vllm-plain": (None, 1),
    # The same rule as copy1: longest match of 1 to 16 tokens, latest first, then 32 tokens.
    "vllm-ngram": (dict(method="ngram", num_speculative_tokens=32,
                        prompt_lookup_min=1, prompt_lookup_max=16), 2),
    "vllm-suffix8": (dict(SUFFIX, num_speculative_tokens=8), 2),
    "vllm-suffix32": (dict(SUFFIX, num_speculative_tokens=32), 2),
}

image = (
    base.apt_install("build-essential")
    .pip_install("torch==2.7.1", "accelerate==1.8.1", *HF_PINS)
    .run_commands(
        "pip install uv",
        "uv venv /opt/vllm --python 3.12",
        f"uv pip install --python /opt/vllm/bin/python vllm=={VLLM}",
    )
    .add_local_python_source(
        "grouped", "specdec", "modal_app", "modal_fast", "modal_dflash", "dflash", "dspark", "modal_dspark",
        "modal_repeat", "modal_copy_probe", "modal_edit_models", "lookup", "modal_copy_large",
    )
    .add_local_file(ROOT / "bench" / "race_vllm.py", WORKER)
)


def vllm_env(environ):
    env = {key: value for key, value in environ.items() if key != "PYTHONPATH"}
    return dict(env, HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")


@app.function(image=image, **{**copy_gpu_options, "timeout": 5400,
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def race(run_id: str, problems: list, setups: tuple = tuple(SETUPS), grouped: bool = False):
    from transformers import AutoTokenizer, GenerationConfig

    volume.reload()
    path = model_path(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    eos = end_token_ids(GenerationConfig.from_pretrained(path), tokenizer)
    rows, left_out = encode_problems(tokenizer, problems, True)
    print(f"{len(rows)} prompts, left out {left_out}", flush=True)
    failed = []
    for name in setups:
        speculative, repeats = SETUPS[name]
        job, out = Path(f"/tmp/{name}-job.json"), Path(f"/tmp/{name}.json")
        job.write_text(json.dumps(dict(
            name=name, model_path=str(path), max_len=MAX_LEN, max_new=MAX_NEW, eos=eos,
            speculative_config=speculative, repeats=repeats, rows=rows,
        )))
        done = subprocess.run(["/opt/vllm/bin/python", WORKER, str(job), str(out)],
                              env=vllm_env(os.environ), cwd="/tmp")
        if done.returncode or not out.is_file():
            failed.append(name)
            print(f"{name} failed with exit code {done.returncode}", flush=True)
            continue
        _save(run_id, name, json.loads(out.read_text()))
    run_ours.local(run_id, problems, skip_long=True, runs=OURS, grouped=grouped)
    if failed:
        raise RuntimeError(f"vLLM setups failed: {failed}")


@app.function(image=image, volumes={str(DATA): volume}, timeout=3600, memory=32768)
def prepare():
    return prepare_model.local()


@app.local_entrypoint()
def main(folder: str, n: int = 0, setups: str = ",".join(SETUPS), grouped: bool = False):
    if n < 0:
        raise ValueError(f"n must be >= 0 (0 means all), got {n}")
    names = tuple(setups.split(","))
    if set(names) - set(SETUPS):
        raise ValueError(f"setups must be from {list(SETUPS)}, got {setups}")
    problems = unseen_problems(folder)
    problems = problems[:n] if n else problems
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"race-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    prepare.remote()
    try:
        race.remote(run_id, problems, names, grouped)
    finally:
        _download_results(run_id, local)
