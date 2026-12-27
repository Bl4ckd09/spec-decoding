import json
import os
import random
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

import modal

from modal_app import (DATA, HF_REVISIONS, ROOT, TARGET, _download_results, _encode,
                       _hf_path, _save, gpu_options, volume)
from modal_code_quality import SCORE_CHUNK, app as code_quality_app, run_tests
from modal_dflash import CACHE, _run_config
from modal_dspark import (DRAFT, DRAFT_PATH, DRAFT_REVISION, compile_cache,
                          cpu as dspark_cpu, image as dspark_image,
                          int4_compile_cache, int4_image as dspark_int4_image)
from modal_repeat import _load_and_warm


app = modal.App("spec-decoding-answer-time")
app.include(code_quality_app)
MAX_LEN = 1536
MAX_NEW = 1024
K = 7
# This MBPP prompt is too long for the 1,536-token cache. Its tests hold very long lists.
TOO_LONG = {413}
STYLES = {"normal": "", "code-only": "\n\nReturn only the code block, with no explanation."}
PRECISIONS = ("bf16", "int4-g32")

cpu = dspark_cpu.add_local_python_source(
    "modal_dspark", "modal_repeat", "modal_code_quality", "code_tasks"
)
bf16_image = dspark_image.add_local_python_source(
    "modal_dspark", "modal_repeat", "modal_code_quality"
)
int4_image = dspark_int4_image.add_local_python_source(
    "modal_dspark", "modal_repeat", "modal_code_quality"
)
answer_gpu_options = {
    **gpu_options,
    "timeout": 3600,
    "retries": 0,
    "max_containers": 3,
    "single_use_containers": True,
}


def select_tasks(tasks, n):
    if n >= len(tasks):
        return list(tasks)
    humaneval = [task for task in tasks if task["dataset"] == "humaneval"]
    mbpp = [task for task in tasks if task["dataset"] == "mbpp"]
    n_he = round(n * len(humaneval) / len(tasks))
    rng = random.Random(0)
    picked = rng.sample(humaneval, n_he) + rng.sample(mbpp, n - n_he)
    return sorted(picked, key=lambda task: task["index"])


def _style_file(style):
    return f"hf-compiled-{DRAFT}-answers-{style}-k{K}-t0.0.json"


@app.function(image=cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_answers(n: int = 300):
    from huggingface_hub import snapshot_download

    from code_tasks import load_tasks

    volume.reload()
    snapshot_download(f"Qwen/{TARGET}", revision=HF_REVISIONS[TARGET],
                      local_dir=_hf_path(TARGET),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    snapshot_download(f"deepseek-ai/{DRAFT}", revision=DRAFT_REVISION,
                      local_dir=DRAFT_PATH, allow_patterns=["*.json", "*.safetensors"])
    volume.commit()

    tasks = select_tasks([task for task in load_tasks() if task["index"] not in TOO_LONG], n)
    encoded = {}
    too_long = []
    for style, suffix in STYLES.items():
        prompts = _encode([
            (str(task["index"]), task["dataset"], task["prompt"] + suffix) for task in tasks
        ])
        encoded[style] = prompts
        for prompt, kind, ids in prompts:
            if len(ids) + MAX_NEW + 7 > MAX_LEN:
                too_long.append(f"{kind}:{prompt} ({style})")
    if too_long:
        raise ValueError(
            f"Prompt + MAX_NEW + 7 exceeds MAX_LEN={MAX_LEN}: {', '.join(too_long)}"
        )
    return encoded


def _run_answers(run_id, prompts_by_style, precision, cache_vol):
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

    import torch
    from transformers import AutoTokenizer

    from dspark import generate_dspark

    volume.reload()
    cache_vol.reload()
    probe = next(iter(prompts_by_style.values()))
    _eager, target, draft, gen, eos, check_graphs, warmup_seconds = _load_and_warm(
        probe, precision, cache_vol, max_len=MAX_LEN
    )
    print(f"[{precision}] warmup: {warmup_seconds:.1f}s")
    tokenizer = AutoTokenizer.from_pretrained(_hf_path(TARGET), local_files_only=True)
    vol_id = f"{run_id}-{precision}"

    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            for style, prompts in prompts_by_style.items():
                start = perf_counter()
                path = DATA / "results" / vol_id / _style_file(style)
                volume.reload()
                if path.is_file():
                    existing = json.loads(path.read_text())
                    if existing and all("text" in row for row in existing):
                        print(f"[{precision}] {style}: skip existing "
                              f"({perf_counter() - start:.1f}s)")
                        continue
                rows = _run_config(
                    vol_id, "hf-compiled", DRAFT, f"answers-{style}", prompts, MAX_NEW,
                    target, draft, generate_dspark, gen, eos, check_graphs,
                    k=K, temperature=0.0, precision=precision,
                )
                for row in rows:
                    ids = row["token_ids"]
                    row["text"] = tokenizer.decode(ids, skip_special_tokens=True)
                    row["style"] = style
                    row["dataset"] = row["kind"]
                    row["truncated"] = (not ids) or (ids[-1] not in eos)
                _save(vol_id, "hf-compiled", DRAFT, f"answers-{style}", K, 0.0, rows)
                print(f"[{precision}] {style}: {perf_counter() - start:.1f}s")


@app.function(image=bf16_image, **{**answer_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def answer_bf16(run_id: str, prompts_by_style: dict, precision: str = "bf16"):
    _run_answers(run_id, prompts_by_style, precision, compile_cache)


@app.function(image=int4_image, **{**answer_gpu_options, "volumes": {str(DATA): volume, CACHE: int4_compile_cache}})
def answer_int4(run_id: str, prompts_by_style: dict, precision: str = "int4-g32"):
    _run_answers(run_id, prompts_by_style, precision, int4_compile_cache)


def _download_run(run_id, local):
    local.mkdir(parents=True, exist_ok=True)
    for precision in PRECISIONS:
        dest = local / precision
        dest.mkdir(parents=True, exist_ok=True)
        _download_results(f"{run_id}-{precision}", dest)


@app.local_entrypoint()
def main(n: int = 300, wait: bool = True):
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"answers-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")

    prompts = prepare_answers.remote(n)
    jobs = ((answer_bf16, "bf16"), (answer_int4, "int4-g32"))
    if not wait:
        for fn, precision in jobs:
            print(f"{precision}: {fn.spawn(run_id, prompts, precision).object_id}")
        return

    errors = []
    try:
        handles = [fn.spawn(run_id, prompts, precision) for fn, precision in jobs]
        for handle in handles:
            try:
                handle.get()
            except Exception as error:
                errors.append(error)
    finally:
        _download_run(run_id, local)
    if errors:
        raise ExceptionGroup("Answer time failures", errors)


@app.local_entrypoint()
def score(run_id: str):
    from code_tasks import build_program, extract_code, load_tasks

    local = ROOT / "results" / run_id
    _download_run(run_id, local)
    tasks = {task["index"]: task for task in load_tasks()}
    programs = []
    for precision in PRECISIONS:
        folder = local / precision
        for path in sorted(folder.glob("*.json")):
            for row in json.loads(path.read_text()):
                index = int(row["prompt"])
                task = tasks[index]
                code = extract_code(row["text"], task["entry_point"])
                programs.append((
                    (precision, row["style"], index),
                    build_program(task, code),
                ))
    mapped = []
    chunks = [programs[i:i + SCORE_CHUNK] for i in range(0, len(programs), SCORE_CHUNK)]
    for chunk_result in run_tests.map(chunks):
        mapped.extend(chunk_result)
    by_key = {tuple(key) if not isinstance(key, tuple) else key: (status, error)
              for key, status, error in mapped}
    exec_rows = []
    for (precision, style, index), _program in programs:
        status, error = by_key[(precision, style, index)]
        exec_rows.append(dict(
            precision=precision, style=style, index=index, status=status, error=error,
        ))
    (local / "exec.json").write_text(json.dumps(exec_rows, indent=2) + "\n")
    print(f"Wrote {local / 'exec.json'} ({len(exec_rows)} rows)")
