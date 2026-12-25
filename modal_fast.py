import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import modal

from modal_app import (DRAFTS, KS, ROOT, TARGET, _hf_path, _row, _save, cpu_image,
                       gpu_options, hf_image, prepare, volume)


app = modal.App("spec-decoding-fast")
image = hf_image.add_local_python_source("modal_app")
MAX_LEN = 512
WARMUP = 3
REPEATS = 60


@app.function(image=cpu_image.add_local_python_source("modal_app"),
              volumes=gpu_options["volumes"], timeout=2400, memory=32768)
def prepare_fast(drafts, small):
    return prepare.local(drafts, small, False)[1]


@app.function(image=image, **(gpu_options | {"timeout": 2400}))
def fast_sweep(draft, run_id, prompts, small):
    import torch
    from torch._dynamo.utils import counters
    from torch._inductor.cudagraph_trees import ExecutionState, get_manager
    from transformers import AutoModelForCausalLM

    from specdec import HFModel, StaticHFModel, generate_plain, generate_spec

    def load(model):
        return AutoModelForCausalLM.from_pretrained(
            _hf_path(model), local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map="cuda",
        )

    limit, ks = (32, (4,)) if small else (128, KS)
    if len(prompts) != (2 if small else 16):
        raise ValueError(f"Unexpected prompt count: {len(prompts)}")
    for prompt, _, ids in prompts:
        if len(ids) + limit - 1 > MAX_LEN:
            raise ValueError(f"Prompt {prompt} and generation exceed max_len={MAX_LEN}")
    target_lengths = (1, *(k + 1 for k in ks))
    draft_lengths = (1, 2)
    target_model, draft_model = load(TARGET), load(draft)
    eos = target_model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    sync = torch.cuda.synchronize
    gen = torch.Generator(device="cuda")

    with torch.inference_mode():
        target = StaticHFModel(target_model, MAX_LEN, target_lengths)
        proposer = StaticHFModel(draft_model, MAX_LEN, draft_lengths)
        eager = HFModel(target_model)
        eager_draft = HFModel(draft_model)
        probe = torch.tensor(prompts[0][2], device="cuda")
        skip_count = counters["inductor"]["cudagraph_skips"]

        sync()
        warm_start = perf_counter()
        generate_plain(eager, probe, 16, 0, gen, eos)
        eager.crop(0)
        eager_draft.prefill(probe[:-1])
        for _ in range(WARMUP):
            eager_draft.crop(len(probe) - 1)
            eager_draft.forward(probe[-1:])

        warmed = set()
        for name, model, lengths in ((TARGET, target, target_lengths),
                                     (draft, proposer, draft_lengths)):
            for length in lengths:
                prefix, block = probe[:-length], probe[-length:]
                model.crop(0)
                model.prefill(prefix)
                for _ in range(WARMUP):
                    model.crop(len(prefix))
                    model.forward(block)
                manager = get_manager(probe.device.index, create_if_none_exists=False)
                if (manager is None or manager.path_state != ExecutionState.EXECUTION
                        or manager.current_node.id in warmed
                        or counters["inductor"]["cudagraph_skips"] != skip_count):
                    raise RuntimeError(f"CUDA graph replay missing for {name}, length {length}")
                warmed.add(manager.current_node.id)
        sync()
        warmup_seconds = perf_counter() - warm_start
        recordings = manager.debug_fail_counter

        def check_graphs():
            if counters["inductor"]["cudagraph_skips"] != skip_count:
                raise RuntimeError("Inductor skipped CUDA graph capture or replay")
            if manager.debug_fail_counter != recordings:
                raise RuntimeError("CUDA graph was recorded again after warm-up")

        def config(backend, variant, k=0):
            model = eager if backend == "hf" else target
            rows = []
            for seed, (prompt, kind, ids) in enumerate(prompts):
                model.crop(0)
                if k:
                    proposer.crop(0)
                torch.cuda.reset_peak_memory_stats()
                # Graph pools and both static caches stay resident for the whole sweep.
                start_vram = torch.cuda.memory_allocated()
                gen.manual_seed(seed)
                if k:
                    output, stats = generate_spec(model, proposer, ids, limit, k, 0, gen, eos)
                else:
                    output, stats = generate_plain(model, ids, limit, 0, gen, eos)
                check_graphs()
                stats.update(decode_seconds=stats.pop("seconds"), token_ids=output,
                             start_vram_bytes=start_vram,
                             peak_vram_bytes=torch.cuda.max_memory_allocated())
                rows.append(_row(backend, draft, "bf16", variant, k, 0.0,
                                 prompt, kind, len(output), stats))
            _save(run_id, backend, draft, variant, k, 0.0, rows)

        with torch.compiler.set_stance("fail_on_recompile"):
            config("hf", "plain_start")
            config("hf-compiled", "plain_start")
            for k in ks:
                config("hf-compiled", "spec", k)
            config("hf-compiled", "plain_end")
            config("hf", "plain_end")

            prefix, token = probe[:-1], probe[-1:]
            models = {"hf-compiled": proposer, "hf": eager_draft}
            samples = {backend: [] for backend in models}
            for model in models.values():
                model.crop(0)
                model.prefill(prefix)
            for _ in range(REPEATS):
                for backend, model in models.items():
                    model.crop(len(prefix))
                    sync()
                    start = perf_counter()
                    model.forward(token)
                    sync()
                    samples[backend].append(1000 * (perf_counter() - start))
                check_graphs()

    metrics = dict(draft=draft, warmup_seconds=warmup_seconds, repeats=REPEATS,
                   cached_draft_prefix_tokens=len(prefix),
                   cached_draft_forward_wall_ms={name: median(ms) for name, ms in samples.items()})
    _save(run_id, "hf-compiled", draft, "metrics", 0, 0.0, [metrics])
    print(json.dumps(metrics))


def _run(drafts, small):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"fast-{'smoke-' if small else ''}{stamp}-{uuid4().hex[:8]}"
    prefix = f"results/{run_id}"
    local = ROOT / prefix
    local.mkdir(parents=True)
    print(f"Results: {local}")
    prompts = prepare_fast.remote(drafts, small)
    try:
        errors = [result for result in fast_sweep.starmap(
            [(draft, run_id, prompts, small) for draft in drafts], return_exceptions=True,
        ) if isinstance(result, Exception)]
    finally:
        for entry in volume.listdir("results"):
            if entry.path.strip("/") == prefix:
                for file in volume.listdir(prefix):
                    with (local / Path(file.path).name).open("wb") as out:
                        for chunk in volume.read_file(file.path):
                            out.write(chunk)
                break
    if errors:
        raise ExceptionGroup("Fast benchmark failures", errors)


@app.local_entrypoint()
def main():
    _run(DRAFTS, False)


@app.local_entrypoint()
def smoke(draft: str = DRAFTS[0]):
    if draft not in DRAFTS:
        raise ValueError(f"Choose one of {DRAFTS}")
    _run((draft,), True)
