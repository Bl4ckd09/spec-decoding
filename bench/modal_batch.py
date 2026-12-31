import json
import os
from datetime import datetime, timezone
from statistics import median
from uuid import uuid4

import modal

from modal_app import DATA, ROOT, _download_results, gpu_options, volume
from modal_dflash import CACHE, _check_prompts, _measure, _warm
from modal_dspark import DRAFT_PATH, compile_cache, int4_compile_cache
from modal_fast import _graph_guards
from modal_repeat import _cache_capacity, bf16_image, cpu, int4_image, prepare_repeat
from probe_batch import load_target

app = modal.App("spec-decoding-batch")
ALLOWED_PRECISIONS = ("bf16", "int4-g32")
ALLOWED_BATCHES = (1, 4, 8, 16, 32, 64)
ALLOWED_GPUS = ("L4", "A100", "H100")
ALLOWED_PREFILL = ("single", "batch", "both")
VERIFY = 8
STEP_REPEATS = 20

batch_cpu = cpu.add_local_python_source("modal_repeat", "modal_fast", "probe_batch")
batch_bf16 = bf16_image.add_local_python_source("modal_repeat", "batch", "probe_batch", "grouped")
batch_int4 = int4_image.add_local_python_source("modal_repeat", "batch", "probe_batch", "int4", "grouped")
batch_gpu_options = {
    **gpu_options,
    "timeout": 3600,
    "retries": 0,
    "single_use_containers": True,
    "max_containers": 3,
}


def _parse_batches(batches):
    values = [int(part) for part in str(batches).split(",") if part.strip()]
    if not values or any(value not in ALLOWED_BATCHES for value in values):
        raise ValueError(f"batches must be a subset of {ALLOWED_BATCHES}, got {batches!r}")
    return values


def _validate(precision, batches, gpu="L4", requests=48, small=False, prefill="single"):
    if precision not in ALLOWED_PRECISIONS:
        raise ValueError(f"Unsupported precision={precision!r}; expected one of {ALLOWED_PRECISIONS}")
    if gpu not in ALLOWED_GPUS:
        raise ValueError(f"Unsupported gpu={gpu!r}; expected one of {ALLOWED_GPUS}")
    if precision == "int4-g32" and gpu != "L4":
        raise ValueError("4-bit stays L4 only")
    if requests < 48:
        raise ValueError(f"requests must be at least 48, got {requests}")
    if small and requests != 48:
        raise ValueError("requests must stay 48 when small")
    if prefill not in ALLOWED_PREFILL:
        raise ValueError(f"Unsupported prefill={prefill!r}; expected one of {ALLOWED_PREFILL}")
    return _parse_batches(batches)


def _cycle_prompts(prompts, requests):
    width = len(prompts)
    return [prompts[i % width] for i in range(requests)]


def _first_diff(plain, spec):
    n = min(len(plain), len(spec))
    for i in range(n):
        if plain[i] != spec[i]:
            return i
    if len(plain) != len(spec):
        return n
    return None


@app.function(image=batch_cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_batch():
    return prepare_repeat.local(False)


def _fill_rows(batch_target, batch_draft, single_target, single_draft, prompts, batch):
    import torch

    seeds, features, lengths = [], [], []
    feat_width = None
    for row in range(batch):
        if row < len(prompts):
            ids = torch.tensor(prompts[row][2], device=single_target.device)
            single_target.crop(0)
            logits, feat = single_target.prefill_with_features(ids)
            single_draft.prefill(feat)
            batch_target.load_row(row, single_target.cache, single_target.length)
            batch_draft.load_row(row)
            seeds.append(logits.argmax())
            features.append(feat.new_zeros(VERIFY, feat.shape[-1]))
            lengths.append(single_target.length)
            feat_width = feat.shape[-1]
        else:
            seeds.append(seeds[0].new_zeros(()))
            features.append(features[0].new_zeros(VERIFY, feat_width))
            lengths.append(0)
    device = single_target.device
    return (torch.stack(seeds), torch.stack(features),
            torch.tensor(lengths, device=device), feat_width)


def load_and_warm_batch(prompts, batch, small, precision, cache_vol, expected=None,
                       warm_prefill=False, sizes=(), grouped=False, ks=(VERIFY - 1,), short_width=0,
                       prefill_rows=4):
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

    import torch

    from batch import PREFILL_LENGTH, PREFILL_ROWS, BatchDraft, BatchTarget
    from dflash import DFlashTarget
    from dspark import VERIFY_BLOCK_SIZE, DSparkDraft

    limit = 32 if small else 128
    if expected is None:
        expected = 4 if small else 48
    _check_prompts(prompts, small, limit, VERIFY_BLOCK_SIZE, expected=expected)
    capacity = _cache_capacity(prompts, limit, PREFILL_LENGTH if warm_prefill else 0)
    if short_width and not max(len(ids) for _, _, ids in prompts) + max(ks) + 1 <= short_width < capacity:
        raise ValueError("short_width must fit the warmup check and be below cache capacity")
    volume.reload()
    cache_vol.reload()
    model, layer_ids, sync = load_target(precision)
    if grouped:
        from grouped import use_grouped_attention
        use_grouped_attention(model)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())

    with torch.inference_mode():
        single_target = DFlashTarget(model, layer_ids, capacity, compile=False,
                                     block_size=VERIFY_BLOCK_SIZE)
        single_draft = DSparkDraft.from_pretrained(DRAFT_PATH, model, capacity, compile=False).eval()
        batch_target = BatchTarget(model, layer_ids, batch, capacity, compile=True,
                                   sizes=sizes, checks=len(ks), short_width=short_width)
        batch_draft = BatchDraft(single_draft, batch, compile=True, sizes=sizes,
                                 grouped=grouped, short_width=short_width, checks=len(ks))
        require_replay, check_graphs = _graph_guards(model.device)
        if warm_prefill:
            for rows in PREFILL_ROWS:
                if rows > batch or rows > prefill_rows:
                    continue
                ids = torch.zeros(rows, PREFILL_LENGTH, device=model.device, dtype=torch.long)
                lengths = torch.full((rows,), PREFILL_LENGTH, device=model.device, dtype=torch.long)
                row_ids = torch.arange(rows, device=model.device)

                def run_prefill(ids=ids, lengths=lengths, row_ids=row_ids):
                    _, features = batch_target.prefill(ids, lengths, row_ids)
                    batch_draft.prefill(features, row_ids)
                    return features

                _warm(f"B={batch} prefill{rows}", run_prefill, require_replay)
        seeds, features, lengths, _ = _fill_rows(
            batch_target, batch_draft, single_target, single_draft, prompts, batch)
        offsets = torch.arange(VERIFY, device=model.device)
        counts = torch.zeros(batch, device=model.device, dtype=torch.long)
        plain_ids = seeds[:, None]
        plain_pos = lengths[:, None]
        # Contiguous inputs of k + 1 positions, as generate_batch passes them.
        verify = {}
        for k in ks:
            ids = torch.zeros(batch, k + 1, device=model.device, dtype=torch.long)
            ids[:, 0] = seeds
            verify[k] = (ids, lengths[:, None] + offsets[:k + 1], features[:, :k + 1].contiguous())

        def run_plain(rows=batch, width=None):
            return batch_target.step(plain_ids[:rows], plain_pos[:rows], width=width)

        def run_check(rows=batch, k=max(ks), width=None):
            ids, pos, _ = verify[k]
            return batch_target.step(ids[:rows], pos[:rows], width=width)

        def run_draft(rows=batch, k=max(ks), width=None):
            return batch_draft.propose(seeds[:rows], verify[k][2][:rows], lengths[:rows], counts[:rows],
                                       width=width, return_logits=False)

        for rows in sorted({*sizes, batch}, reverse=True):
            for width in ((None, short_width) if short_width else (None,)):
                label = f"B={rows} width={width or capacity}"
                _warm(f"{label} plain", lambda: run_plain(rows, width), require_replay)
                for k in ks:
                    for name, call in (("check", run_check), ("draft", run_draft)):
                        _warm(f"{label} {name} k={k}", lambda: call(rows, k, width), require_replay)
    cache_vol.commit()

    return dict(
        torch=torch, model=model, sync=sync, eos=eos, limit=limit,
        single_target=single_target, single_draft=single_draft,
        batch_target=batch_target, batch_draft=batch_draft, check_graphs=check_graphs,
        run_plain=run_plain, run_check=run_check, run_draft=run_draft,
    )


def _compare_outputs(plain, spec, token_prompts, single_target, model):
    import torch

    differences = []
    max_gap = None
    for prompt, plain_out, spec_out in zip(token_prompts, plain, spec):
        pos = _first_diff(plain_out, spec_out)
        if pos is None:
            continue
        shared = plain_out[:pos]
        ids = torch.tensor(prompt + shared, device=model.device)
        single_target.crop(0)
        logits, _ = single_target.prefill_with_features(ids)
        top = logits.float().topk(2).values
        gap = float(top[0] - top[1])
        max_gap = gap if max_gap is None else max(max_gap, gap)
        differences.append(dict(
            position=pos,
            plain=plain_out[pos] if pos < len(plain_out) else None,
            spec=spec_out[pos] if pos < len(spec_out) else None,
            gap=gap,
        ))
    return differences, len(differences), max_gap


def _run_batch(prompts, batch, small, precision, cache_vol, run_id, gpu="L4", requests=48,
               prefill="single", grouped=False, short_width=0):
    loaded = load_and_warm_batch(
        prompts, batch, small, precision, cache_vol, warm_prefill=prefill != "single",
        grouped=grouped, short_width=short_width)
    torch = loaded["torch"]
    model, sync, eos, limit = loaded["model"], loaded["sync"], loaded["eos"], loaded["limit"]
    single_target, single_draft = loaded["single_target"], loaded["single_draft"]
    batch_target, batch_draft = loaded["batch_target"], loaded["batch_draft"]
    check_graphs = loaded["check_graphs"]
    from batch import generate_batch

    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"b{batch}.json"
    record = dict(batch=batch, precision=precision, max_new=limit, cache_capacity=batch_target.max_len,
                  n_prompts=len(prompts),
                  gpu=gpu, gpu_name=torch.cuda.get_device_name(),
                  requests=len(prompts) if small else requests, grouped=grouped,
                  runs=[])

    def save():
        path.write_text(json.dumps(record, indent=2) + "\n")
        volume.commit()

    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            def measure_steps(width):
                return {
                    name: median([_measure(sync, check_graphs, lambda: loaded[f"run_{name}"](width=width))
                                  for _ in range(STEP_REPEATS)])
                    for name in ("plain", "check", "draft")
                }

            if short_width:
                # A single step time would misstate overhead when a run uses both widths.
                record["short_width"] = short_width
                record["step_ms_by_width"] = {
                    str(short_width): measure_steps(short_width),
                    str(batch_target.max_len): measure_steps(None),
                }
            else:
                record["step_ms"] = measure_steps(None)
        if not small:
            prompts = _cycle_prompts(prompts, requests)
            record["n_prompts"] = len(prompts)
        torch.cuda.reset_peak_memory_stats()
        token_prompts = [ids for _, _, ids in prompts]
        order = (("plain", None, None), ("spec", batch_draft, single_draft),
                 ("spec", batch_draft, single_draft), ("plain", None, None))
        modes = ("single", "batch") if prefill == "both" else (prefill,)
        with torch.compiler.set_stance("fail_on_recompile"):
            for mode in modes:
                for kind, draft, draft_single in order:
                    outputs, stats = generate_batch(
                        batch_target, single_target, token_prompts, limit, eos,
                        draft=draft, single_draft=draft_single,
                        batch_prefill=mode == "batch",
                    )
                    sync()
                    check_graphs()
                    record["runs"].append(dict(
                        kind=kind, outputs=outputs, stats=stats, prefill=mode))
                    save()

        def mode_runs(mode):
            return [run for run in record["runs"] if run["prefill"] == mode]

        compares = {}
        for mode in modes:
            runs = mode_runs(mode)
            differences, n_differ, max_gap = _compare_outputs(
                runs[0]["outputs"], runs[1]["outputs"], token_prompts, single_target, model)
            compares[mode] = dict(
                differences=differences, n_differ=n_differ, max_logit_gap=max_gap,
                spec_runs_equal=runs[1]["outputs"] == runs[2]["outputs"],
            )
        primary = compares[modes[0]]
        record.update(
            differences=primary["differences"], n_differ=primary["n_differ"],
            max_logit_gap=primary["max_logit_gap"],
            spec_runs_equal=primary["spec_runs_equal"],
            peak_memory_bytes=torch.cuda.max_memory_allocated(),
        )
        if prefill == "both":
            record["prefill_compare"] = compares
            spec_single = mode_runs("single")[1]["outputs"]
            spec_batch = mode_runs("batch")[1]["outputs"]
            record["n_differ_modes"] = sum(
                left != right for left, right in zip(spec_single, spec_batch))
        save()
    cache_vol.commit()
    return record


@app.function(image=batch_bf16, **{**batch_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run_batch_bf16(prompts: list, batch: int, small: bool, run_id: str, requests: int = 48,
                  prefill: str = "single", grouped: bool = False, short_width: int = 0):
    return _run_batch(prompts, batch, small, "bf16", compile_cache, run_id, "L4", requests, prefill,
                      grouped, short_width)


@app.function(image=batch_bf16, **{**batch_gpu_options, "gpu": "A100-40GB",
                                  "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run_batch_bf16_a100(prompts: list, batch: int, small: bool, run_id: str, requests: int = 48,
                       prefill: str = "single", grouped: bool = False, short_width: int = 0):
    return _run_batch(prompts, batch, small, "bf16", compile_cache, run_id, "A100", requests, prefill,
                      grouped, short_width)


@app.function(image=batch_bf16, **{**batch_gpu_options, "gpu": "H100",
                                  "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run_batch_bf16_h100(prompts: list, batch: int, small: bool, run_id: str, requests: int = 48,
                       prefill: str = "single", grouped: bool = False, short_width: int = 0):
    return _run_batch(prompts, batch, small, "bf16", compile_cache, run_id, "H100", requests, prefill,
                      grouped, short_width)


@app.function(image=batch_int4, **{**batch_gpu_options, "volumes": {str(DATA): volume, CACHE: int4_compile_cache}})
def run_batch_int4(prompts: list, batch: int, small: bool, run_id: str, requests: int = 48,
                  prefill: str = "single", grouped: bool = False, short_width: int = 0):
    return _run_batch(prompts, batch, small, "int4-g32", int4_compile_cache, run_id, "L4", requests,
                      prefill, grouped, short_width)


@app.local_entrypoint()
def main(precision: str = "bf16", batches: str = "1,4,8", small: bool = False,
         gpu: str = "L4", requests: int = 48, prefill: str = "single",
         grouped: bool = False, short_width: int = 0):
    selected = _validate(precision, batches, gpu, requests, small, prefill)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"batch-{precision}-{gpu}-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True, exist_ok=True)
    prompts = prepare_batch.remote()
    if small:
        prompts = prompts[:4]
    errors = []
    if precision == "int4-g32":
        fn = run_batch_int4
    elif gpu == "A100":
        fn = run_batch_bf16_a100
    elif gpu == "H100":
        fn = run_batch_bf16_h100
    else:
        fn = run_batch_bf16
    try:
        outcomes = list(fn.starmap(
            [(prompts, batch, small, run_id, requests, prefill, grouped, short_width) for batch in selected],
            return_exceptions=True,
        ))
        errors.extend(item for item in outcomes if isinstance(item, Exception))
    finally:
        _download_results(run_id, local)
    if errors:
        raise ExceptionGroup("Batch benchmark failures", errors)
