"""Time batched plain, check and draft steps with stock and grouped attention, on one GPU."""
import gc
import json
import os
from datetime import datetime, timezone
from statistics import median
from types import SimpleNamespace
from uuid import uuid4

import modal

from modal_app import DATA, ROOT, _download_results, volume
from modal_batch import (_compare_outputs, _cycle_prompts, _run_batch, batch_bf16, batch_cpu,
                         batch_gpu_options, load_and_warm_batch, prepare_batch)
from modal_dflash import CACHE, MAX_LEN, _measure
from modal_dspark import compile_cache
from probe_batch import load_target

app = modal.App("spec-decoding-probe-attention")
BATCHES = (16, 64)
REPEATS = 40
image = batch_bf16.add_local_python_source("modal_batch")


@app.function(image=batch_cpu.add_local_python_source("modal_batch"), volumes={str(DATA): volume},
              timeout=3600, memory=32768)
def prepare():
    return prepare_batch.local()


def _cache(second):
    # The compiler keeps cache files open, so only the first load may reload the cache volume.
    return SimpleNamespace(reload=lambda: None, commit=compile_cache.commit) if second else compile_cache


def _free():
    import torch

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()


@app.function(image=image, **{**batch_gpu_options, "gpu": os.environ.get("PROBE_GPU", "H100"),
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def probe(run_id: str, prompts: list, batch: int):
    import torch

    record = dict(gpu_name=torch.cuda.get_device_name(), rows=[])
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    expected = None
    for grouped in (False, True):
        torch.cuda.reset_peak_memory_stats()
        loaded = load_and_warm_batch(prompts, batch, False, "bf16", _cache(grouped), grouped=grouped)
        row = dict(batch=batch, grouped=grouped)
        with torch.inference_mode(), torch.compiler.set_stance("fail_on_recompile"):
            for name in ("plain", "check", "draft"):
                times = [_measure(loaded["sync"], loaded["check_graphs"], loaded[f"run_{name}"])
                         for _ in range(REPEATS)]
                row[f"{name}_ms"] = median(times)
                row[f"{name}_range"] = [min(times), max(times)]
            logits = loaded["run_check"]()[0].float()
            if expected is None:
                expected = logits.cpu()
            logits = logits.cpu()
            row["same_tokens"] = (logits.argmax(-1) == expected.argmax(-1)).float().mean().item()
            row["largest_logit_change"] = (logits - expected).abs().max().item()
        row["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
        record["rows"].append(row)
        print(json.dumps(row), flush=True)
        (folder / f"b{batch}.json").write_text(json.dumps(record, indent=2) + "\n")
        volume.commit()
        del loaded, logits
        _free()


@app.local_entrypoint()
def main(batches: str = ",".join(map(str, BATCHES))):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"probe-attention-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    try:
        prompts = prepare.remote()
        list(probe.starmap([(run_id, prompts, int(item)) for item in batches.split(",")]))
    finally:
        _download_results(run_id, local)


@app.function(image=image, **{**batch_gpu_options, "gpu": "H100",
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def compare(run_id: str, prompts: list, batch: int, requests: int):
    """The whole benchmark with stock and then grouped attention, in one container."""
    import torch
    from dflash import DFlashTarget
    from dspark import VERIFY_BLOCK_SIZE

    records = []
    for name, grouped in (("stock", False), ("grouped", True)):
        records.append(_run_batch(prompts, batch, False, "bf16", _cache(grouped), f"{run_id}-{name}",
                                  "H100", requests, "batch", grouped))
        _free()
    model, layer_ids, _ = load_target("bf16")
    tokens = [ids for _, _, ids in _cycle_prompts(prompts, requests)]
    changes = dict(gpu_name=torch.cuda.get_device_name())
    with torch.inference_mode():
        single = DFlashTarget(model, layer_ids, MAX_LEN, compile=False, block_size=VERIFY_BLOCK_SIZE)
        for index, kind in enumerate(("plain", "spec")):
            stock, new = (record["runs"][index] for record in records)
            if stock["kind"] != kind or new["kind"] != kind:
                raise ValueError(f"run {index} is not {kind}")
            rows, count, largest = _compare_outputs(stock["outputs"], new["outputs"], tokens, single, model)
            changes[kind] = dict(n_differ=count, max_logit_gap=largest, gaps=sorted(r["gap"] for r in rows))
    folder = DATA / "results" / f"{run_id}-grouped"
    (folder / f"changes{batch}.json").write_text(json.dumps(changes, indent=2) + "\n")
    volume.commit()


@app.local_entrypoint()
def full(batches: str = ",".join(map(str, BATCHES)), requests: int = 192):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"batch-bf16-H100-{stamp}-{uuid4().hex[:8]}"
    try:
        prompts = prepare.remote()
        list(compare.starmap([(run_id, prompts, int(item), requests) for item in batches.split(",")]))
    finally:
        for name in ("stock", "grouped"):
            local = ROOT / "results" / f"{run_id}-{name}"
            local.mkdir(parents=True)
            _download_results(local.name, local)
            print(f"Results: {local}")


@app.function(image=image, **{**batch_gpu_options, "gpu": "H100",
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def long_queue(run_id: str, prompts: list, batch: int, requests: int):
    _run_batch(prompts, batch, False, "bf16", compile_cache, run_id, "H100", requests, "batch", True)


@app.local_entrypoint()
def queue(sizes: str = "64x192,64x768,128x1536"):
    """Grouped attention with `slots x requests`. A short queue leaves slots empty at the end."""
    pairs = [tuple(int(part) for part in item.split("x")) for item in sizes.split(",")]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"batch-bf16-H100-{stamp}-{uuid4().hex[:8]}"
    jobs = [(f"{base}-q{requests}", batch, requests) for batch, requests in pairs]
    try:
        prompts = prepare.remote()
        list(long_queue.starmap([(run_id, prompts, batch, requests) for run_id, batch, requests in jobs]))
    finally:
        for run_id, _, _ in jobs:
            local = ROOT / "results" / run_id
            local.mkdir(parents=True, exist_ok=True)
            _download_results(run_id, local)
            for path in local.glob("*.json"):
                path.write_text(json.dumps(json.loads(path.read_text())) + "\n")
            print(f"Results: {local}")
