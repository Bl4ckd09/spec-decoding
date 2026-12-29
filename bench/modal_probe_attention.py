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
from modal_batch import batch_bf16, batch_cpu, batch_gpu_options, load_and_warm_batch, prepare_batch
from modal_dflash import CACHE, _measure
from modal_dspark import compile_cache

app = modal.App("spec-decoding-probe-attention")
BATCHES = (16, 64)
REPEATS = 40
image = batch_bf16.add_local_python_source("modal_batch")


@app.function(image=batch_cpu.add_local_python_source("modal_batch"), volumes={str(DATA): volume},
              timeout=3600, memory=32768)
def prepare():
    return prepare_batch.local()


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
        # The compiler keeps cache files open, so only the first load may reload the cache volume.
        cache = (SimpleNamespace(reload=lambda: None, commit=compile_cache.commit) if grouped
                 else compile_cache)
        loaded = load_and_warm_batch(prompts, batch, False, "bf16", cache, grouped=grouped)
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
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()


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
