import gc
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import modal

from modal_app import (DATA, HF_REVISIONS, ROOT, TARGET, _download_results, _encode,
                       _hf_path, gpu_options, volume)
from modal_dflash import CACHE, MAX_LEN, _check_prompts, _run_config, _warm
from modal_dspark import (DRAFT, DRAFT_PATH, DRAFT_REVISION, compile_cache,
                          cpu as dspark_cpu, image as dspark_image,
                          int4_compile_cache, int4_image as dspark_int4_image)


app = modal.App("spec-decoding-repeat")
PROMPTS48 = "/opt/prompts48.json"
PRECISIONS = {
    "bf16": (16, False),
    "int4-g32": (4, False),
    "int4-g32-hqq": (4, True),
}
VERIFY_BLOCK_SIZE = 8

cpu = (
    dspark_cpu
    .add_local_file(ROOT / "bench" / "prompts48.json", PROMPTS48)
    .add_local_python_source("modal_dspark")
)
bf16_image = dspark_image.add_local_python_source("modal_dspark", "repeat_evidence")
int4_image = dspark_int4_image.add_local_python_source("modal_dspark", "repeat_evidence")

repeat_gpu_options = {
    **gpu_options,
    "timeout": 5400,
    "max_containers": 3,
    "single_use_containers": True,
}


def _validate_args(precision, repeats, k):
    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision={precision!r}; expected one of {tuple(PRECISIONS)}")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if not 1 <= k <= VERIFY_BLOCK_SIZE - 1:
        raise ValueError(f"k must be between 1 and {VERIFY_BLOCK_SIZE - 1}, got {k}")


def _cache_capacity(prompts, limit, prefill_width=0):
    # Keep one static graph shape for the whole run, including padded verification.
    longest = max(len(ids) for _, _, ids in prompts)
    return max(prefill_width, longest + limit + VERIFY_BLOCK_SIZE)


def _config_order(repeat_idx, k):
    configs = [
        ("hf", "plain", 0),
        ("hf-compiled", "plain", 0),
        ("hf-compiled", "spec", k),
    ]
    shift = repeat_idx % len(configs)
    return configs[shift:] + configs[:shift]


def _load_prompts48(limit_per_kind, path=PROMPTS48):
    groups = json.loads(Path(path).read_text())
    return [(f"{kind}-{i}", kind, text) for kind, prompts in groups.items()
            for i, text in enumerate(prompts[:limit_per_kind])]


@app.function(image=cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_repeat(small: bool = False, prompt_sha: str = ""):
    from huggingface_hub import snapshot_download

    if prompt_sha:
        from hashlib import sha256
        if sha256(Path(PROMPTS48).read_bytes()).hexdigest() != prompt_sha:
            raise ValueError("Prompt source mismatch")
    volume.reload()
    snapshot_download(f"Qwen/{TARGET}", revision=HF_REVISIONS[TARGET],
                      local_dir=_hf_path(TARGET),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    snapshot_download(f"deepseek-ai/{DRAFT}", revision=DRAFT_REVISION,
                      local_dir=DRAFT_PATH, allow_patterns=["*.json", "*.safetensors"])
    volume.commit()

    limit = 32 if small else 128
    expected = 2 if small else 48
    encoded = _encode(_load_prompts48(1 if small else 24))
    _check_prompts(encoded, small, limit, VERIFY_BLOCK_SIZE, expected=expected)
    return encoded


def _load_and_warm(prompts, precision, cache_vol, max_len=MAX_LEN):
    target_bits, hqq = PRECISIONS[precision]

    import torch
    from transformers import AutoModelForCausalLM

    from dflash import DFlashTarget
    from dspark import VERIFY_BLOCK_SIZE as DSPARK_VERIFY_BLOCK_SIZE, DSparkDraft
    from modal_fast import _graph_guards
    from specdec import HFModel, generate_plain

    sync = torch.cuda.synchronize
    model = AutoModelForCausalLM.from_pretrained(
        _hf_path(TARGET), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda",
    )
    if target_bits == 4:
        from int4 import quantise_target

        quantise_target(model, group_size=32, hqq=hqq)
        gc.collect()
    sync()
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    dspark_layers = json.loads((DRAFT_PATH / "config.json").read_text())["target_layer_ids"]
    gen = torch.Generator(device=model.device)

    with torch.inference_mode():
        eager = HFModel(model)
        probe = torch.tensor(prompts[0][2], device=model.device)
        target = DFlashTarget(model, dspark_layers, max_len, compile=True,
                              block_size=DSPARK_VERIFY_BLOCK_SIZE)
        draft = DSparkDraft.from_pretrained(DRAFT_PATH, model, max_len, compile=True).eval()
        prefix, block = probe[:-DSPARK_VERIFY_BLOCK_SIZE], probe[-DSPARK_VERIFY_BLOCK_SIZE:]
        require_replay, check_graphs = _graph_guards(model.device)

        def run_target(decoder, prefix_ids, call, ids):
            decoder.crop(len(prefix_ids))
            return call(ids)

        sync()
        start = perf_counter()
        generate_plain(eager, probe, 16, 0, gen, eos)
        eager.crop(0)
        _, prefix_features = target.prefill_with_features(prefix)
        _warm("dspark target.forward(1)",
              lambda: run_target(target, prefix, target.forward, block[:1]),
              require_replay)
        logits, features = _warm("dspark target.verify(8)",
                                 lambda: run_target(target, prefix, target.verify, block),
                                 require_replay)
        seed_token = logits[-1].argmax().reshape(1)
        del logits

        def propose_dspark():
            draft.prefill(prefix_features)
            return draft.propose(seed_token, features, return_logits=False)

        _warm("dspark.propose(greedy)", propose_dspark, require_replay)
        sync()
        warmup_seconds = perf_counter() - start
        cache_vol.commit()
    return eager, target, draft, gen, eos, check_graphs, warmup_seconds


def _run_repeat(repeat_run_id, repeat_idx, prompts, precision, k, cache_vol, config, small=False):
    from repeat_evidence import check_worker, digest, prompt_records
    from importlib.metadata import version

    check_worker(config["source"], __file__)
    if (config["prompts"] != prompt_records(prompts) or config["k"] != k
            or config["precision"] != precision or config["small"] != small
            or config["cache_capacity"] != _cache_capacity(prompts, 32 if small else 128)
            or config["target_revision"] != HF_REVISIONS[TARGET]
            or config["draft_revision"] != DRAFT_REVISION):
        raise ValueError("Repeat worker configuration mismatch")
    _validate_args(precision, 1, k)
    limit = 32 if small else 128
    expected = 2 if small else 48
    _check_prompts(prompts, small, limit, VERIFY_BLOCK_SIZE, expected=expected)

    os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

    import torch
    from dspark import generate_dspark

    volume.reload()
    cache_vol.reload()
    eager, target, draft, gen, eos, check_graphs, warmup_seconds = _load_and_warm(
        prompts, precision, cache_vol, max_len=config["cache_capacity"]
    )
    print(f"Repeat r{repeat_idx} ({precision}) warmup: {warmup_seconds:.1f}s")

    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            for backend, variant, cfg_k in _config_order(repeat_idx, k):
                decoder = eager if backend == "hf" else target
                _run_config(repeat_run_id, backend, DRAFT, variant, prompts, limit, decoder, draft,
                            generate_dspark, gen, eos, check_graphs, k=cfg_k, temperature=0.0,
                            precision=precision, record_seed=True)

    files = {p.name: digest(p.read_bytes()) for p in (DATA / "results" / repeat_run_id).glob("*.json")}
    packages = ["torch", "transformers", "triton"] + (["torchao"] if precision != "bf16" else [])
    return dict(run=repeat_run_id, files=files, config_sha256=digest(config),
                device=torch.cuda.get_device_name(), packages={p: version(p) for p in packages})


@app.function(image=bf16_image, **{**repeat_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def repeat_bf16(repeat_run_id: str, repeat_idx: int, prompts: list, precision: str, k: int, config: dict,
                small: bool = False):
    return _run_repeat(repeat_run_id, repeat_idx, prompts, precision, k, compile_cache, config, small=small)


@app.function(image=int4_image, **{**repeat_gpu_options, "volumes": {str(DATA): volume, CACHE: int4_compile_cache}})
def repeat_int4(repeat_run_id: str, repeat_idx: int, prompts: list, precision: str, k: int, config: dict,
                small: bool = False):
    return _run_repeat(repeat_run_id, repeat_idx, prompts, precision, k, int4_compile_cache, config, small=small)


@app.local_entrypoint()
def main(precision: str = "bf16", repeats: int = 3, k: int = 7, small: bool = False):
    from repeat_evidence import launch, prompt_records, seal
    from report_repeat import summarize

    n_repeats = 1 if small else repeats
    _validate_args(precision, n_repeats, k)
    source = launch(ROOT, precision)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"repeat-{precision}-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")

    prompts = prepare_repeat.remote(small, source["files"]["bench/prompts48.json"])
    config = dict(source=source, precision=precision, repeats=n_repeats, k=k, small=small,
                  limit=32 if small else 128, prompts=prompt_records(prompts),
                  cache_capacity=_cache_capacity(prompts, 32 if small else 128),
                  target_revision=HF_REVISIONS[TARGET], draft_revision=DRAFT_REVISION)
    fn = repeat_bf16 if precision == "bf16" else repeat_int4
    args = [(f"{run_id}-r{i}", i, prompts, precision, k, config, small) for i in range(n_repeats)]
    errors = []
    try:
        outcomes = list(fn.starmap(args, return_exceptions=True))
        errors.extend(item for item in outcomes if isinstance(item, Exception))
    finally:
        for i in range(n_repeats):
            r_dir = local / f"r{i}"
            r_dir.mkdir(parents=True, exist_ok=True)
            _download_results(f"{run_id}-r{i}", r_dir)
            if not any(r_dir.iterdir()):
                r_dir.rmdir()
    if errors:
        raise ExceptionGroup("Repeat benchmark failures", errors)
    seal(local, config, outcomes)
    summarize(local)
