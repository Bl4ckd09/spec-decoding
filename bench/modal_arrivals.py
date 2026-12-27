import json
import random
from datetime import datetime, timezone
from uuid import uuid4

import modal

from modal_app import DATA, ROOT, _download_results, gpu_options, volume
from modal_batch import batch_bf16, batch_cpu, load_and_warm_batch
from modal_dflash import CACHE
from modal_dspark import compile_cache
from modal_repeat import prepare_repeat

app = modal.App("spec-decoding-arrivals")
SLOTS = 16
MAX_NEW = 128
RUNS = ((0, "plain"), (0, "spec"), (1, "spec"), (1, "plain"))

arrivals_cpu = batch_cpu.add_local_python_source("modal_batch")
arrivals_bf16 = batch_bf16.add_local_python_source("modal_batch")
arrivals_gpu_options = {
    **gpu_options,
    "timeout": 3600,
    "retries": 0,
    "single_use_containers": True,
    "max_containers": 3,
}


def make_arrivals(n, rate, seed):
    rng = random.Random(seed)
    times = [0.0]
    stamp = 0.0
    for _ in range(n - 1):
        stamp += rng.expovariate(rate)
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
    if not values or any(value <= 0 or value != value for value in values):
        raise ValueError(f"rates must be positive numbers, got {rates!r}")
    return values


def _validate(rates, n):
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return _parse_rates(rates)


@app.function(image=arrivals_cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_arrivals():
    return prepare_repeat.local(False)


@app.function(image=arrivals_bf16, **{**arrivals_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run_arrivals(prompts: list, rate: float, n: int, run_id: str):
    from batch import generate_batch

    loaded = load_and_warm_batch(prompts, SLOTS, False, "bf16", compile_cache)
    torch = loaded["torch"]
    sync, eos = loaded["sync"], loaded["eos"]
    single_target, single_draft = loaded["single_target"], loaded["single_draft"]
    batch_target, batch_draft = loaded["batch_target"], loaded["batch_draft"]
    check_graphs = loaded["check_graphs"]
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"r{rate}.json"
    record = dict(rate=rate, n=n, slots=SLOTS, max_new=MAX_NEW, runs=[])

    def save():
        path.write_text(json.dumps(record, indent=2) + "\n")
        volume.commit()

    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            for seed, kind in RUNS:
                indices = make_requests(prompts, n, seed)
                arrivals = make_arrivals(n, rate, seed)
                token_prompts = [prompts[i][2] for i in indices]
                draft = batch_draft if kind == "spec" else None
                draft_single = single_draft if kind == "spec" else None
                outputs, stats = generate_batch(
                    batch_target, single_target, token_prompts, MAX_NEW, eos,
                    draft=draft, single_draft=draft_single, arrivals=arrivals,
                )
                sync()
                check_graphs()
                record["runs"].append(dict(
                    rate=rate, seed=seed, kind=kind, prompt_indices=indices,
                    arrivals=arrivals, outputs=outputs, stats=stats,
                ))
                save()
    compile_cache.commit()
    return record


@app.local_entrypoint()
def main(rates: str = "0.4,0.8,1.6", n: int = 96):
    selected = _validate(rates, n)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"arrivals-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True, exist_ok=True)
    prompts = prepare_arrivals.remote()
    errors = []
    try:
        outcomes = list(run_arrivals.starmap(
            [(prompts, rate, n, run_id) for rate in selected],
            return_exceptions=True,
        ))
        errors.extend(item for item in outcomes if isinstance(item, Exception))
    finally:
        _download_results(run_id, local)
    if errors:
        raise ExceptionGroup("Arrivals benchmark failures", errors)
