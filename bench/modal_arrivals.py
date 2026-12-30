import json
import random
from datetime import datetime, timezone
from math import isfinite
from uuid import uuid4

import modal

from arrival_evidence import SEEDS, check_rate
from modal_app import DATA, ROOT, _download_results, gpu_options, volume
from modal_batch import batch_bf16, batch_cpu, load_and_warm_batch
from modal_dflash import CACHE
from modal_dspark import compile_cache
from modal_repeat import prepare_repeat

app = modal.App("spec-decoding-arrivals")
SLOTS = 16
MAX_NEW = 128
RUNS = ((0, "plain"), (0, "spec"), (1, "spec"), (1, "plain"))
SIZES = (1, 2, 4, 8, 16)
# "-small" runs the smallest size that holds the active requests.
SIZE_RUNS = ((0, "plain"), (0, "plain-small"), (0, "spec"), (0, "spec-small"),
             (1, "spec-small"), (1, "spec"), (1, "plain-small"), (1, "plain"))

arrivals_cpu = batch_cpu.add_local_python_source("modal_batch", "arrival_evidence")
arrivals_bf16 = batch_bf16.add_local_python_source("modal_batch", "arrival_evidence")
arrivals_gpu_options = {
    **gpu_options,
    "timeout": 7200,
    "retries": 0,
    "single_use_containers": True,
    "max_containers": 3,
}


def make_arrivals(n, rate, seed):
    check_rate(rate)
    rng = random.Random(seed)
    times = [0.0]
    stamp = 0.0
    for _ in range(n - 1):
        stamp += rng.expovariate(rate)
        if not isfinite(stamp):
            raise ValueError("Arrival schedule exceeds finite time range")
        times.append(stamp)
    return times


def make_requests(prompts, n, seed):
    rng = random.Random(seed)
    order = []
    width = len(prompts)
    while len(order) < n:
        cycle = list(range(width))
        rng.shuffle(cycle)
        order.extend(cycle)
    return order[:n]


def _parse_rates(rates):
    values = [float(part) for part in str(rates).split(",") if part.strip()]
    for rate in values:
        check_rate(rate)
    if not values or len(set(values)) != len(values):
        raise ValueError("Expected distinct arrival rates, one per result file")
    return values


def _validate(rates, n):
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    selected = _parse_rates(rates)
    for rate in selected:
        for seed in SEEDS:
            make_arrivals(n, rate, seed)  # Reject overflow before dispatch.
    return selected


@app.function(image=arrivals_cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_arrivals():
    return prepare_repeat.local(False)


@app.function(image=arrivals_bf16, **{**arrivals_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run_arrivals(prompts: list, rate: float, n: int, run_id: str, small_batches: bool = False,
                 grouped: bool = False):
    from batch import generate_batch

    loaded = load_and_warm_batch(prompts, SLOTS, False, "bf16", compile_cache,
                                 sizes=SIZES if small_batches else (), grouped=grouped)
    torch = loaded["torch"]
    sync, eos = loaded["sync"], loaded["eos"]
    single_target, single_draft = loaded["single_target"], loaded["single_draft"]
    batch_target, batch_draft = loaded["batch_target"], loaded["batch_draft"]
    check_graphs = loaded["check_graphs"]
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"r{rate}.json"
    record = dict(rate=rate, n=n, slots=SLOTS, max_new=MAX_NEW, runs=[],
                  gpu_name=torch.cuda.get_device_name(), grouped=grouped)
    if small_batches:
        record["sizes"] = list(SIZES)

    def save():
        path.write_text(json.dumps(record, indent=2) + "\n")
        volume.commit()

    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            for seed, kind in SIZE_RUNS if small_batches else RUNS:
                indices = make_requests(prompts, n, seed)
                arrivals = make_arrivals(n, rate, seed)
                token_prompts = [prompts[i][2] for i in indices]
                spec = kind.startswith("spec")
                draft = batch_draft if spec else None
                draft_single = single_draft if spec else None
                outputs, stats = generate_batch(
                    batch_target, single_target, token_prompts, MAX_NEW, eos,
                    draft=draft, single_draft=draft_single, arrivals=arrivals,
                    sizes=SIZES if kind.endswith("-small") else None,
                )
                sync()
                check_graphs()
                record["runs"].append(dict(
                    rate=rate, seed=seed, kind=kind, prompt_indices=indices,
                    arrivals=arrivals, outputs=outputs, stats=stats,
                ))
                save()
                print(f"rate {rate} seed {seed} {kind} done", flush=True)
        record["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
        save()
    compile_cache.commit()
    return record


@app.function(image=arrivals_bf16, **{**arrivals_gpu_options, "volumes": {str(DATA): volume}})
def measure_gaps(run_id: str, prompts: list):
    """Top-two logit gaps where small batches first change an answer."""
    import torch
    from dflash import DFlashTarget
    from dspark import VERIFY_BLOCK_SIZE
    from arrival_evidence import validated_runs
    from modal_batch import _compare_outputs
    from modal_dflash import MAX_LEN
    from probe_batch import load_target

    volume.reload()
    model, layer_ids, _ = load_target("bf16")
    folder = DATA / "results" / run_id
    found = {}
    with torch.inference_mode():
        single = DFlashTarget(model, layer_ids, MAX_LEN, compile=False, block_size=VERIFY_BLOCK_SIZE)
        for path in sorted(folder.glob("r*.json")):
            record = json.loads(path.read_text())
            runs = {(run["seed"], run["kind"]): run for run in validated_runs(record, len(prompts))}
            for kind in ("plain", "spec"):
                # The same prompt and answers come back often, so each pair is measured once.
                pairs = {(i, tuple(a), tuple(b)) for seed in (0, 1) for i, a, b in zip(
                    runs[seed, kind]["prompt_indices"], runs[seed, kind]["outputs"],
                    runs[seed, f"{kind}-small"]["outputs"], strict=True) if a != b}
                pairs = sorted(pairs)
                rows, _, largest = _compare_outputs(
                    [list(a) for _, a, _ in pairs], [list(b) for _, _, b in pairs],
                    [list(prompts[i][2]) for i, _, _ in pairs], single, model)
                found[f"{path.stem} {kind}"] = dict(
                    different_pairs=len(pairs), largest_gap=largest,
                    gaps=sorted(row["gap"] for row in rows))
    (folder / "gaps.json").write_text(json.dumps(found, indent=2) + "\n")
    volume.commit()
    return found


@app.local_entrypoint()
def gaps(folder: str):
    path = ROOT / folder
    if not list(path.glob("r*.json")):
        raise ValueError(f"No arrivals results in {path}")
    found = measure_gaps.remote(path.name, prepare_arrivals.remote())
    (path / "gaps.json").write_text(json.dumps(found, indent=2) + "\n")
    for name, row in found.items():
        print(name, row["different_pairs"], row["largest_gap"])


@app.local_entrypoint()
def main(rates: str = "0.4,0.8,1.6", n: int = 96, small_batches: bool = False,
         grouped: bool = False):
    selected = _validate(rates, n)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"arrivals-{'small-' if small_batches else ''}{'grouped-' if grouped else ''}{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True, exist_ok=True)
    prompts = prepare_arrivals.remote()
    errors = []
    try:
        outcomes = list(run_arrivals.starmap(
            [(prompts, rate, n, run_id, small_batches, grouped) for rate in selected],
            return_exceptions=True,
        ))
        errors.extend(item for item in outcomes if isinstance(item, Exception))
    finally:
        _download_results(run_id, local)
    if errors:
        raise ExceptionGroup("Arrivals benchmark failures", errors)
