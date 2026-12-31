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
from modal_batch import (STEP_REPEATS, VERIFY, _compare_outputs, _cycle_prompts, _run_batch,
                         batch_bf16, batch_cpu, batch_gpu_options, load_and_warm_batch, prepare_batch)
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


@app.function(image=image, **{**batch_gpu_options, "gpu": "H100",
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def guesses(run_id: str, prompts: list, batch: int, requests: int, ks: list):
    """Plain decoding and speculation with each number of guesses, in one container."""
    from batch import generate_batch

    loaded = load_and_warm_batch(prompts, batch, False, "bf16", compile_cache,
                                 warm_prefill=True, grouped=True, ks=ks)
    torch, sync, check_graphs = loaded["torch"], loaded["sync"], loaded["check_graphs"]
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(batch=batch, requests=requests, gpu_name=torch.cuda.get_device_name(),
                  cache_capacity=loaded["batch_target"].max_len, step_ms={}, runs=[], compare={})

    def save():
        (folder / f"g{batch}.json").write_text(json.dumps(record, indent=2) + "\n")
        volume.commit()

    def step_ms(call):
        return median([_measure(sync, check_graphs, call) for _ in range(STEP_REPEATS)])

    tokens = [ids for _, _, ids in _cycle_prompts(prompts, requests)]
    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            record["step_ms"]["plain"] = step_ms(loaded["run_plain"])
            for name in ("check", "draft"):
                call = loaded[f"run_{name}"]
                record["step_ms"][name] = {k: step_ms(lambda: call(k=k)) for k in ks}
            torch.cuda.reset_peak_memory_stats()
            for k in (None, *ks, *reversed(ks), None):
                spec = {} if k is None else dict(
                    draft=loaded["batch_draft"], single_draft=loaded["single_draft"], k=k)
                outputs, stats = generate_batch(
                    loaded["batch_target"], loaded["single_target"], tokens, loaded["limit"],
                    loaded["eos"], batch_prefill=True, **spec)
                sync()
                check_graphs()
                record["runs"].append(dict(kind="plain" if k is None else "spec", k=k,
                                           outputs=outputs, stats=stats))
                save()
        plain = record["runs"][0]["outputs"]
        for k in ks:
            first, second = (run["outputs"] for run in record["runs"] if run["k"] == k)
            differences, n_differ, max_gap = _compare_outputs(
                plain, first, tokens, loaded["single_target"], loaded["model"])
            record["compare"][k] = dict(differences=differences, n_differ=n_differ,
                                        max_logit_gap=max_gap,
                                        spec_runs_equal=first == second)
        record["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
        save()
    compile_cache.commit()


@app.function(image=image, **{**batch_gpu_options, "gpu": "L4",
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def guesses_l4(run_id: str, prompts: list, batch: int, requests: int, ks: list):
    guesses.local(run_id, prompts, batch, requests, ks)


@app.function(image=image, **{**batch_gpu_options, "gpu": "A100-40GB",
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def guesses_a100(run_id: str, prompts: list, batch: int, requests: int, ks: list):
    guesses.local(run_id, prompts, batch, requests, ks)


@app.local_entrypoint()
def fewer(sizes: str = "64x768,128x1536", ks: str = "2,3,4,7", gpu: str = "H100"):
    fns = {"L4": guesses_l4, "A100": guesses_a100, "H100": guesses}
    if gpu not in fns:
        raise ValueError(f"gpu must be one of {tuple(fns)}, got {gpu!r}")
    pairs = [tuple(int(part) for part in item.split("x")) for item in sizes.split(",")]
    counts = [int(item) for item in ks.split(",")]
    # A repeated k would warm the same CUDA graph twice, which fails.
    if len(set(counts)) != len(counts) or not all(1 <= k < VERIFY for k in counts):
        raise ValueError(f"ks must be different values from 1 to {VERIFY - 1}, got {ks!r}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"guesses-{gpu}-{stamp}-{uuid4().hex[:8]}"
    try:
        prompts = prepare.remote()
        list(fns[gpu].starmap([(run_id, prompts, batch, requests, counts) for batch, requests in pairs]))
    finally:
        local = ROOT / "results" / run_id
        local.mkdir(parents=True, exist_ok=True)
        _download_results(run_id, local)
        for path in local.glob("*.json"):
            path.write_text(json.dumps(json.loads(path.read_text())) + "\n")
        print(f"Results: {local}")


def _parse_group_settings(settings, batch):
    from batch import PREFILL_ROWS

    parsed = []
    try:
        items = [item.split(":") for item in str(settings).split(",") if item.strip()]
        parsed = [(int(rows), int(refill)) for rows, refill in items]
    except ValueError as error:
        raise ValueError(f"settings must be prefill_rows:refill_at pairs, got {settings!r}") from error
    if not parsed or len(set(parsed)) != len(parsed):
        raise ValueError(f"settings must be different prefill_rows:refill_at pairs, got {settings!r}")
    for rows, refill in parsed:
        if rows not in PREFILL_ROWS:
            raise ValueError(f"prefill_rows must be one of {PREFILL_ROWS}, got {rows}")
        if not 1 <= refill <= batch:
            raise ValueError(f"refill_at must be an int from 1 to {batch}, got {refill}")
    return parsed


def _compare_reused(base, other, tokens, single_target, model):
    cache = {}
    differences, n_differ, max_gap = [], 0, None
    for prompt, left, right in zip(tokens, base, other):
        if left == right:
            continue
        n_differ += 1
        key = (tuple(prompt), tuple(left), tuple(right))
        if key not in cache:
            rows, _, gap = _compare_outputs([left], [right], [prompt], single_target, model)
            cache[key] = (rows[0], gap)
        row, gap = cache[key]
        differences.append(row)
        max_gap = gap if max_gap is None else max(max_gap, gap)
    return differences, n_differ, max_gap


@app.function(image=image, **{**batch_gpu_options, "gpu": "H100",
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def prefill_groups(run_id: str, prompts: list, batch: int, requests: int, k: int, settings: list):
    """Plain decoding and speculation for each prefill group setting, in one container."""
    from batch import PREFILL_LENGTH, PREFILL_ROWS, generate_batch

    loaded = load_and_warm_batch(prompts, batch, False, "bf16", compile_cache,
                                 warm_prefill=True, grouped=True, ks=[k],
                                 prefill_rows=max(rows for rows, _ in settings))
    torch, sync, check_graphs = loaded["torch"], loaded["sync"], loaded["check_graphs"]
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(batch=batch, requests=requests, k=k, settings=settings,
                  gpu_name=torch.cuda.get_device_name(),
                  cache_capacity=loaded["batch_target"].max_len, prefill_ms={}, runs=[], compare={})

    def save():
        (folder / f"p{batch}.json").write_text(json.dumps(record, indent=2) + "\n")
        volume.commit()

    tokens = [ids for _, _, ids in _cycle_prompts(prompts, requests)]
    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            for rows in PREFILL_ROWS:
                if rows > min(batch, max(rows for rows, _ in settings)):
                    continue
                ids = torch.zeros(rows, PREFILL_LENGTH, device=loaded["model"].device, dtype=torch.long)
                lengths = torch.full((rows,), PREFILL_LENGTH, device=ids.device, dtype=torch.long)
                row_ids = torch.arange(rows, device=ids.device)

                def run_prefill(ids=ids, lengths=lengths, row_ids=row_ids):
                    _, features = loaded["batch_target"].prefill(ids, lengths, row_ids)
                    loaded["batch_draft"].prefill(features, row_ids)
                    return features

                record["prefill_ms"][rows] = median(
                    [_measure(sync, check_graphs, run_prefill) for _ in range(STEP_REPEATS)])
            torch.cuda.reset_peak_memory_stats()
            order = [(kind, setting) for setting in settings for kind in ("plain", "spec")]
            for kind, (prefill_rows, refill_at) in (*order, *reversed(order)):
                spec = {} if kind == "plain" else dict(
                    draft=loaded["batch_draft"], single_draft=loaded["single_draft"], k=k)
                outputs, stats = generate_batch(
                    loaded["batch_target"], loaded["single_target"], tokens, loaded["limit"],
                    loaded["eos"], batch_prefill=True, prefill_rows=prefill_rows,
                    refill_at=refill_at, **spec)
                sync()
                check_graphs()
                record["runs"].append(dict(kind=kind, k=None if kind == "plain" else k,
                                           prefill_rows=prefill_rows, refill_at=refill_at,
                                           outputs=outputs, stats=stats))
                save()
        base_rows, base_refill = settings[0]
        for kind in ("plain", "spec"):
            base = next(run["outputs"] for run in record["runs"]
                        if run["kind"] == kind and (run["prefill_rows"], run["refill_at"])
                        == (base_rows, base_refill))
            record["compare"][kind] = {}
            for prefill_rows, refill_at in settings:
                first, second = (run["outputs"] for run in record["runs"]
                                 if run["kind"] == kind
                                 and (run["prefill_rows"], run["refill_at"]) == (prefill_rows, refill_at))
                differences, n_differ, max_gap = _compare_reused(
                    base, first, tokens, loaded["single_target"], loaded["model"])
                record["compare"][kind][f"{prefill_rows}:{refill_at}"] = dict(
                    differences=differences, n_differ=n_differ, max_logit_gap=max_gap,
                    runs_equal=first == second)
        record["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
        save()
    compile_cache.commit()


@app.local_entrypoint()
def groups(sizes: str = "64x768", k: int = 3, settings: str = "4:1,8:1,4:4,8:8,16:16"):
    if type(k) is not int or not 1 <= k < VERIFY:
        raise ValueError(f"k must be an int from 1 to {VERIFY - 1}, got {k!r}")
    pairs = [tuple(int(part) for part in item.split("x")) for item in sizes.split(",")]
    parsed = [_parse_group_settings(settings, batch) for batch, _ in pairs]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"prefillgroups-H100-{stamp}-{uuid4().hex[:8]}"
    try:
        prompts = prepare.remote()
        list(prefill_groups.starmap([
            (run_id, prompts, batch, requests, k, setting)
            for (batch, requests), setting in zip(pairs, parsed)]))
    finally:
        local = ROOT / "results" / run_id
        local.mkdir(parents=True, exist_ok=True)
        _download_results(run_id, local)
        for path in local.glob("*.json"):
            path.write_text(json.dumps(json.loads(path.read_text())) + "\n")
        print(f"Results: {local}")
