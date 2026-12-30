import gc
import json
import os
from statistics import median
from time import perf_counter

import modal

from modal_app import (DATA, HF_PINS, HF_REVISIONS, LLAMA_REVISION, TARGET, _hf_path,
                       _save, base, gpu_options, hf_image, prepare, volume)
from modal_dflash import (CACHE, DRAFT as DFLASH_DRAFT, DRAFT_PATH as DFLASH_PATH,
                          DRAFT_REVISION as DFLASH_REVISION, MAX_LEN, REPEATS,
                          _check_prompts, _convert_target_and_draft, _measure,
                          _replay_mismatches, _run_benchmark, _run_config,
                          _run_llama_spec, _warm, converter as dflash_converter,
                          cpu as dflash_cpu, llama as dflash_llama)


app = modal.App("spec-decoding-dspark")
DRAFT = "dspark_qwen3_8b_block7"
DRAFT_REVISION = "03326e5043815da1f81b109078b2889737c26017"
DRAFT_PATH = DATA / "hf" / DRAFT / DRAFT_REVISION
DRAFT_GGUF = (DATA / "gguf" / LLAMA_REVISION / HF_REVISIONS[TARGET] / DRAFT_REVISION
              / f"{DRAFT}-bf16.gguf")
compile_cache = modal.Volume.from_name("spec-decoding-dspark-compile-cache", create_if_missing=True)
image = hf_image.add_local_python_source("modal_app", "modal_fast", "modal_dflash", "dflash", "dspark")
int4_compile_cache = modal.Volume.from_name("spec-decoding-dspark-int4-compile-cache", create_if_missing=True)
int4_image = (
    base.pip_install("torch==2.7.1", "accelerate==1.8.1", *HF_PINS, "torchao==0.12.0")
    .add_local_python_source("specdec", "modal_app", "modal_fast", "modal_dflash", "dflash", "dspark", "int4")
)
cpu = dflash_cpu.add_local_python_source("modal_dflash")
converter = dflash_converter.add_local_python_source("modal_dflash")
llama = dflash_llama.add_local_python_source("modal_dflash")


@app.function(image=cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_dspark(small):
    from huggingface_hub import snapshot_download

    _, prompts = prepare.local((), small, False)
    snapshot_download(f"deepseek-ai/{DRAFT}", revision=DRAFT_REVISION, local_dir=DRAFT_PATH,
                      allow_patterns=["*.json", "*.safetensors"])
    snapshot_download(f"z-lab/{DFLASH_DRAFT}", revision=DFLASH_REVISION, local_dir=DFLASH_PATH,
                      allow_patterns=["*.json", "*.safetensors"])
    volume.commit()
    return prompts


@app.function(image=converter, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def convert_dspark():
    # In llama.cpp 4d2408ea, Qwen3DSparkModel uses conversion/qwen.py DSparkModel
    # with --target-model-dir (not --dspark, which is for DeepSeek-V4/Mistral4/Inkling2).
    return _convert_target_and_draft(DRAFT_PATH, DRAFT_GGUF, "DSpark")


def _validate_target_bits(target_bits, backend=None):
    if target_bits not in (4, 16):
        raise ValueError(f"Unsupported target_bits={target_bits}; expected 4 or 16")
    if target_bits == 4 and backend is not None and backend != "hf":
        raise ValueError("target_bits=4 only supports backend='hf'")


def _run_dspark_sweep(run_id, prompts, cache_vol, small=False, target_bits=16, hqq=False):
    _validate_target_bits(target_bits)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

    import torch
    from transformers import AutoModelForCausalLM

    from dflash import BLOCK_SIZE as DFLASH_BLOCK_SIZE, DFlashDraft, DFlashTarget, generate_dflash
    from dspark import VERIFY_BLOCK_SIZE, DSparkDraft, generate_dspark
    from modal_fast import _graph_guards
    from specdec import HFModel, generate_plain

    precision = ("int4-g32-hqq" if hqq else "int4-g32") if target_bits == 4 else "bf16"
    limit = 32 if small else 128
    spec = [(7, 0.0), (7, 0.8)] if small else [(4, 0.0), (5, 0.0), (7, 0.0), (7, 0.8)]
    _check_prompts(prompts, small, limit, max(VERIFY_BLOCK_SIZE, DFLASH_BLOCK_SIZE))

    volume.reload()
    cache_vol.reload()
    sync = torch.cuda.synchronize
    before_mem = torch.cuda.memory_allocated()
    model = AutoModelForCausalLM.from_pretrained(
        _hf_path(TARGET), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda",
    )
    if target_bits == 4:
        from int4 import quantise_target

        quantise_target(model, group_size=32, hqq=hqq)
        gc.collect()
    sync()
    target_weight_memory_bytes = torch.cuda.memory_allocated() - before_mem
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    dspark_layers = json.loads((DRAFT_PATH / "config.json").read_text())["target_layer_ids"]
    gen = torch.Generator(device=model.device)

    with torch.inference_mode():
        eager = HFModel(model)
        probe = torch.tensor(prompts[0][2], device=model.device)

        # Phase 1: DSpark sweep (loaded first, then freed before DFlash to stay under 22 GB).
        target = DFlashTarget(model, dspark_layers, MAX_LEN, compile=True, block_size=VERIFY_BLOCK_SIZE)
        draft = DSparkDraft.from_pretrained(DRAFT_PATH, model, MAX_LEN, compile=True).eval()
        prefix, block = probe[:-VERIFY_BLOCK_SIZE], probe[-VERIFY_BLOCK_SIZE:]
        require_replay, check_graphs = _graph_guards(model.device)

        def run_target(decoder, prefix_ids, call, ids):
            decoder.crop(len(prefix_ids))
            return call(ids)

        sync()
        start = perf_counter()
        generate_plain(eager, probe, 16, 0, gen, eos)
        eager.crop(0)
        _, prefix_features = target.prefill_with_features(prefix)
        _warm("dspark target.forward(1)", lambda: run_target(target, prefix, target.forward, block[:1]),
              require_replay)
        logits, features = _warm("dspark target.verify(8)",
                                 lambda: run_target(target, prefix, target.verify, block),
                                 require_replay)
        seed_token = logits[-1].argmax().reshape(1)
        del logits

        def propose_dspark(noise=None):
            draft.prefill(prefix_features)
            return draft.propose(seed_token, features, noise, return_logits=noise is not None)

        _warm("dspark.propose(greedy)", propose_dspark, require_replay)
        if any(t > 0 for _, t in spec):
            warm_noise = draft.gumbel_noise(gen)
            _warm("dspark.propose(sampled)", lambda: propose_dspark(warm_noise), require_replay)
        sync()
        warmup_seconds = perf_counter() - start
        cache_vol.commit()
        greedy = []

        def config(backend, variant, k=0, temperature=0.0):
            decoder = eager if backend == "hf" else target
            rows = _run_config(run_id, backend, DRAFT, variant, prompts, limit, decoder, draft,
                               generate_dspark, gen, eos, check_graphs, k=k, temperature=temperature,
                               precision=precision)
            if not temperature:
                greedy.append((backend, DRAFT, variant, k, rows))
            return rows

        with torch.compiler.set_stance("fail_on_recompile"):
            config("hf", "plain_start")
            reference = config("hf-compiled", "plain_start")
            for k, temperature in spec:
                config("hf-compiled", "spec", k, temperature)
            config("hf-compiled", "plain_end")
            config("hf", "plain_end")

            target_ms, draft_ms = [], []
            target.crop(0)
            target.prefill_with_features(prefix)
            for _ in range(REPEATS):
                target.crop(len(prefix))
                target_ms.append(_measure(sync, check_graphs, lambda: target.verify(block)))
                draft.prefill(prefix_features)
                draft_ms.append(_measure(sync, check_graphs, lambda: draft.propose(seed_token, features, return_logits=False)))
            metrics = dict(draft=DRAFT, warmup_seconds=warmup_seconds, repeats=REPEATS,
                           cached_prefix_tokens=len(prefix), target_verify_wall_ms=median(target_ms),
                           draft_propose_wall_ms=median(draft_ms))
            if target_bits == 4:
                metrics.update(precision=precision, target_weight_memory_bytes=target_weight_memory_bytes)
            _save(run_id, "hf-compiled", DRAFT, "metrics", 0, 0.0, [metrics])
            print(json.dumps(metrics))

            replays = _replay_mismatches(run_id, target, prompts, reference, greedy, gen, eos, check_graphs)

        if target_bits == 4:
            return

        del draft, target, prefix_features, features
        gc.collect()
        torch.cuda.empty_cache()

        # Phase 2: DFlash K=15 direct comparison in the same container.
        dflash_layers = json.loads((DFLASH_PATH / "config.json").read_text())["dflash_config"]["target_layer_ids"]
        dflash_target = DFlashTarget(model, dflash_layers, MAX_LEN, compile=True)
        dflash_draft = DFlashDraft.from_pretrained(DFLASH_PATH, model, MAX_LEN, compile=True).eval()
        df_prefix, df_block = probe[:-DFLASH_BLOCK_SIZE], probe[-DFLASH_BLOCK_SIZE:]
        require_replay, check_graphs = _graph_guards(model.device)

        sync()
        start = perf_counter()
        _, df_prefix_features = dflash_target.prefill_with_features(df_prefix)
        _warm("dflash target.forward(1)",
              lambda: run_target(dflash_target, df_prefix, dflash_target.forward, df_block[:1]),
              require_replay)
        df_logits, df_features = _warm("dflash target.verify(16)",
                                       lambda: run_target(dflash_target, df_prefix, dflash_target.verify, df_block),
                                       require_replay)
        df_seed = df_logits[-1].argmax().reshape(1)
        del df_logits

        def propose_dflash():
            dflash_draft.prefill(df_prefix_features)
            return dflash_draft.propose(df_seed, df_features)

        _warm("dflash.propose(16 context rows)", propose_dflash, require_replay)
        sync()
        dflash_warmup = perf_counter() - start
        cache_vol.commit()

        with torch.compiler.set_stance("fail_on_recompile"):
            df_rows = _run_config(run_id, "hf-compiled", DFLASH_DRAFT, "spec", prompts, limit,
                                  dflash_target, dflash_draft, generate_dflash, gen, eos, check_graphs,
                                  k=15, temperature=0.0)
            target_ms, draft_ms = [], []
            dflash_target.crop(0)
            dflash_target.prefill_with_features(df_prefix)
            for _ in range(REPEATS):
                dflash_target.crop(len(df_prefix))
                target_ms.append(_measure(sync, check_graphs, lambda: dflash_target.verify(df_block)))
                dflash_draft.prefill(df_prefix_features)
                draft_ms.append(_measure(sync, check_graphs, lambda: dflash_draft.propose(df_seed, df_features)))
            dflash_metrics = dict(draft=DFLASH_DRAFT, warmup_seconds=dflash_warmup, repeats=REPEATS,
                                  cached_prefix_tokens=len(df_prefix),
                                  target_verify_wall_ms=median(target_ms),
                                  draft_propose_wall_ms=median(draft_ms))
            _save(run_id, "hf-compiled", DFLASH_DRAFT, "metrics", 0, 0.0, [dflash_metrics])
            print(json.dumps(dflash_metrics))

            _replay_mismatches(run_id, dflash_target, prompts, reference,
                               [("hf-compiled", DFLASH_DRAFT, "spec", 15, df_rows)],
                               gen, eos, check_graphs, replays=replays)


@app.function(image=image, **{**gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def dspark_sweep(run_id, prompts, small=False, target_bits: int = 16, hqq: bool = False):
    _run_dspark_sweep(run_id, prompts, compile_cache, small=small, target_bits=target_bits, hqq=hqq)


@app.function(image=int4_image, **{**gpu_options, "volumes": {str(DATA): volume, CACHE: int4_compile_cache}})
def dspark_sweep_int4(run_id, prompts, small=False, target_bits: int = 4, hqq: bool = False):
    _run_dspark_sweep(run_id, prompts, int4_compile_cache, small=small, target_bits=target_bits, hqq=hqq)


@app.function(image=llama, **gpu_options)
def llama_dspark(run_id, prompts, precision, has_draft, small=False):
    limit = 32 if small else 128
    _run_llama_spec(run_id, prompts, precision, has_draft, DRAFT, DRAFT_GGUF,
                    "draft-dspark", (7,), limit)


class _RemoteCall:
    def __init__(self, fn, **kwargs):
        self.fn, self.kwargs = fn, kwargs

    def remote(self, *args):
        return self.fn.remote(*args, **self.kwargs)


def _run(small, backend, target_bits=16, hqq=False):
    _validate_target_bits(target_bits, backend)
    prefix = "dspark-int4" if target_bits == 4 else "dspark"
    hf_fn = (_RemoteCall(dspark_sweep_int4, target_bits=4, hqq=hqq)
             if target_bits == 4 else dspark_sweep)
    _run_benchmark(prefix, small, backend, prepare_dspark, hf_fn,
                   convert_dspark, llama_dspark, "DSpark")


@app.local_entrypoint()
def main(backend: str = "both", target_bits: int = 16, hqq: bool = False):
    _run(False, backend, target_bits, hqq)


@app.local_entrypoint()
def smoke(backend: str = "hf", target_bits: int = 16, hqq: bool = False):
    _run(True, backend, target_bits, hqq)
