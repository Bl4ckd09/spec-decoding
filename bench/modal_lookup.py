import json
import os
from datetime import datetime, timezone
from uuid import uuid4

import modal

from modal_app import (DATA, HF_REVISIONS, ROOT, TARGET, _download_results, _encode,
                       _hf_path, gpu_options, volume)
from modal_copy_probe import MAX_LEN as EDITS_MAX_LEN, MAX_NEW as EDITS_MAX_NEW, _select_problems
from modal_dflash import CACHE, MAX_LEN as PROMPTS_MAX_LEN, _warm
from modal_dspark import (DRAFT, DRAFT_PATH, DRAFT_REVISION, compile_cache,
                          cpu as dspark_cpu, image as dspark_image)
from modal_repeat import _load_and_warm, _load_prompts48


app = modal.App("spec-decoding-lookup")
K = 7
PROMPTS_MAX_NEW = 128
EDITS = "/opt/edits.json"
PROMPTS48 = "/opt/prompts48.json"
SETS = ("edits", "prompts48")
RUNS = ("dspark", "copy", "copy", "dspark", "plain")

cpu = (
    dspark_cpu
    .add_local_python_source("modal_dflash", "modal_dspark", "modal_repeat", "modal_copy_probe")
    .add_local_file(ROOT / "bench" / "edits.json", EDITS)
    .add_local_file(ROOT / "bench" / "prompts48.json", PROMPTS48)
)
image = dspark_image.add_local_python_source(
    "modal_dspark", "modal_repeat", "modal_copy_probe", "lookup",
)
lookup_gpu_options = {
    **gpu_options,
    "gpu": "L4",
    "timeout": 7200,
    "retries": 0,
    "single_use_containers": True,
    "max_containers": 2,
}


def _validate_args(which, n, gpu="L4"):
    if which not in (*SETS, "both"):
        raise ValueError(f"which must be edits, prompts48 or both, got {which!r}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if gpu not in ("L4", "H100"):
        raise ValueError(f"gpu must be L4 or H100, got {gpu!r}")


def _prompts48_path():
    if os.path.isfile(PROMPTS48):
        return PROMPTS48
    return str(ROOT / "bench" / "prompts48.json")


@app.function(image=cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_edits(n: int = 50):
    from huggingface_hub import snapshot_download

    volume.reload()
    snapshot_download(f"Qwen/{TARGET}", revision=HF_REVISIONS[TARGET],
                      local_dir=_hf_path(TARGET),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    snapshot_download(f"deepseek-ai/{DRAFT}", revision=DRAFT_REVISION,
                      local_dir=DRAFT_PATH, allow_patterns=["*.json", "*.safetensors"])
    volume.commit()
    return _select_problems(n)


@app.function(image=cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_prompts48():
    from huggingface_hub import snapshot_download

    volume.reload()
    snapshot_download(f"Qwen/{TARGET}", revision=HF_REVISIONS[TARGET],
                      local_dir=_hf_path(TARGET),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    snapshot_download(f"deepseek-ai/{DRAFT}", revision=DRAFT_REVISION,
                      local_dir=DRAFT_PATH, allow_patterns=["*.json", "*.safetensors"])
    volume.commit()
    encoded = _encode(_load_prompts48(24, path=_prompts48_path()))
    if len(encoded) != 48:
        raise ValueError(f"Unexpected prompt count: {len(encoded)}")
    return encoded


def _save(run_id, name, payload):
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload) + "\n")
    tmp.replace(path)
    volume.commit()


def _first_diff(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def _compare(plain_outputs, other_outputs, prompt_ids, target):
    import torch

    n_differ = 0
    max_gap = None
    for prompt, plain, other in zip(prompt_ids, plain_outputs, other_outputs):
        pos = _first_diff(plain, other)
        if pos is None:
            continue
        n_differ += 1
        shared = plain[:pos]
        ids = torch.tensor(list(prompt) + list(shared), device=target.device, dtype=torch.long)
        target.crop(0)
        logits, _ = target.prefill_with_features(ids)
        top = logits.float().topk(2).values
        gap = float(top[0] - top[1])
        max_gap = gap if max_gap is None else max(max_gap, gap)
    return dict(n_differ=n_differ, max_gap=max_gap)


def _warm_copy_verify(target, prompt_ids):
    import torch
    from lookup import COPY_BLOCK
    from modal_fast import _graph_guards

    with torch.inference_mode():
        ids = list(prompt_ids)
        need = COPY_BLOCK + 1
        if len(ids) < need:
            ids = (ids * ((need // max(len(ids), 1)) + 1))[:need]
        probe = torch.tensor(ids, device=target.device)
        prefix, block = probe[:-COPY_BLOCK], probe[-COPY_BLOCK:]
        require_replay, check_graphs = _graph_guards(target.device)
        target.crop(0)
        target.prefill_with_features(prefix)

        def run():
            target.crop(len(prefix))
            return target.verify(block, COPY_BLOCK)

        _warm(f"lookup target.verify({COPY_BLOCK})", run, require_replay)
        return check_graphs


def _generate_one(kind, target, draft, prompt_ids, max_new, gen, eos):
    from dspark import generate_dspark
    from lookup import generate_lookup
    from specdec import generate_plain

    if kind == "plain":
        output, stats = generate_plain(target, prompt_ids, max_new, 0.0, gen, eos)
        return output, stats, None
    accepted = []
    generate = generate_lookup if kind == "copy" else generate_dspark
    output, stats = generate(target, draft, prompt_ids, max_new, K, 0.0, gen, eos,
                             accepted_per_round=accepted)
    return output, stats, accepted


def _run_set(run_id, name, rows, max_new, max_len, cache_vol, gpu="L4"):
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

    import torch
    from lookup import COPY_BLOCK, COPY_LIMIT, MAX_MATCH, MIN_MATCH

    volume.reload()
    cache_vol.reload()
    warm = [(rows[0]["id"], rows[0]["kind"], rows[0]["prompt_ids"])]
    _eager, target, draft, gen, eos, _check_graphs, warmup_seconds = _load_and_warm(
        warm, "bf16", cache_vol, max_len=max_len
    )
    print(f"{name} warmup: {warmup_seconds:.1f}s")
    # Extra COPY_BLOCK shape records a new graph; a fresh guard snapshots after that warm-up.
    check_graphs = _warm_copy_verify(target, rows[0]["prompt_ids"])
    payload = dict(
        set=name,
        gpu_name=torch.cuda.get_device_name(),
        precision="bf16",
        config=dict(k=K, max_new=max_new, max_len=max_len, temperature=0.0,
                    copy_limit=COPY_LIMIT, copy_block=COPY_BLOCK,
                    min_match=MIN_MATCH, max_match=MAX_MATCH, n=len(rows),
                    warmup_seconds=warmup_seconds, gpu=gpu),
        prompts=rows,
        runs=[],
        peak_memory_bytes=None,
        compare=None,
    )
    prompt_ids = [row["prompt_ids"] for row in rows]

    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            for kind in RUNS:
                outputs, stats, rounds = [], [], []
                torch.cuda.reset_peak_memory_stats()
                for seed, row in enumerate(rows):
                    gen.manual_seed(seed)
                    target.crop(0)
                    output, row_stats, accepted = _generate_one(
                        kind, target, draft, row["prompt_ids"], max_new, gen, eos,
                    )
                    check_graphs()
                    outputs.append(output)
                    stats.append(row_stats)
                    rounds.append(accepted)
                payload["runs"].append(dict(
                    kind=kind, outputs=outputs, stats=stats, accepted_per_round=rounds,
                    peak_memory_bytes=torch.cuda.max_memory_allocated(),
                ))
                payload["peak_memory_bytes"] = max(
                    run["peak_memory_bytes"] for run in payload["runs"]
                )
                _save(run_id, name, payload)
                print(f"saved {name} {kind} ({len(payload['runs'])}/{len(RUNS)})")

        dspark_runs = [run for run in payload["runs"] if run["kind"] == "dspark"]
        copy_runs = [run for run in payload["runs"] if run["kind"] == "copy"]
        plain = next(run for run in payload["runs"] if run["kind"] == "plain")
        payload["compare"] = dict(
            dspark=_compare(plain["outputs"], dspark_runs[0]["outputs"], prompt_ids, target),
            copy=_compare(plain["outputs"], copy_runs[0]["outputs"], prompt_ids, target),
            dspark_runs_identical=dspark_runs[0]["outputs"] == dspark_runs[1]["outputs"],
            copy_runs_identical=copy_runs[0]["outputs"] == copy_runs[1]["outputs"],
        )
        payload["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
        _save(run_id, name, payload)
    cache_vol.commit()
    return payload


@app.function(image=image, **{**lookup_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run_edits(run_id: str, problems: list):
    rows = [dict(id=row["id"], kind="edit", name=row["name"], prompt_ids=row["prompt_ids"])
            for row in problems]
    return _run_set(run_id, "edits", rows, EDITS_MAX_NEW, EDITS_MAX_LEN, compile_cache)


@app.function(image=image, **{**lookup_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run_prompts48(run_id: str, prompts: list):
    rows = [dict(id=prompt, kind=kind, prompt_ids=list(ids)) for prompt, kind, ids in prompts]
    return _run_set(run_id, "prompts48", rows, PROMPTS_MAX_NEW, PROMPTS_MAX_LEN, compile_cache)


@app.function(image=image, **{**lookup_gpu_options, "gpu": "H100",
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run_edits_h100(run_id: str, problems: list):
    rows = [dict(id=row["id"], kind="edit", name=row["name"], prompt_ids=row["prompt_ids"])
            for row in problems]
    return _run_set(run_id, "edits", rows, EDITS_MAX_NEW, EDITS_MAX_LEN, compile_cache, gpu="H100")


@app.function(image=image, **{**lookup_gpu_options, "gpu": "H100",
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run_prompts48_h100(run_id: str, prompts: list):
    rows = [dict(id=prompt, kind=kind, prompt_ids=list(ids)) for prompt, kind, ids in prompts]
    return _run_set(run_id, "prompts48", rows, PROMPTS_MAX_NEW, PROMPTS_MAX_LEN, compile_cache,
                    gpu="H100")


@app.local_entrypoint()
def main(which: str = "both", n: int = 50, gpu: str = "L4"):
    _validate_args(which, n, gpu)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = (f"lookup-{stamp}-{uuid4().hex[:8]}" if gpu == "L4"
              else f"lookup-{gpu}-{stamp}-{uuid4().hex[:8]}")
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    jobs = []
    edits = run_edits_h100 if gpu == "H100" else run_edits
    prompts48 = run_prompts48_h100 if gpu == "H100" else run_prompts48
    if which in ("edits", "both"):
        jobs.append(edits.spawn(run_id, prepare_edits.remote(n)))
    if which in ("prompts48", "both"):
        jobs.append(prompts48.spawn(run_id, prepare_prompts48.remote()))
    try:
        for job in jobs:
            job.get()
    finally:
        _download_results(run_id, local)
