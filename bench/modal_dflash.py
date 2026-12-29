import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import zip_longest
from statistics import median
from time import perf_counter
from uuid import uuid4

import modal

from modal_app import (DATA, GGUF_REVISIONS, HF_REVISIONS, LLAMA_REVISION, ROOT, TARGET,
                       _completion, _download_results, _gguf_path, _hf_path, _http, _row,
                       _save, _server, cpu_base_image, cpu_image, gpu_options, hf_image,
                       llama_image, prepare, volume)


app = modal.App("spec-decoding-dflash")
DRAFT = "Qwen3-8B-DFlash-b16"
DRAFT_REVISION = "9b41424b7109f9c5413454f481b09a82b85333f4"
DRAFT_PATH = DATA / "hf" / DRAFT / DRAFT_REVISION
DRAFT_GGUF = (DATA / "gguf" / LLAMA_REVISION / HF_REVISIONS[TARGET] / DRAFT_REVISION
              / f"{DRAFT}-bf16.gguf")
CACHE = "/compile-cache"
compile_cache = modal.Volume.from_name("spec-decoding-dflash-compile-cache", create_if_missing=True)
image = hf_image.add_local_python_source("modal_app", "modal_fast", "dflash")
cpu = cpu_image.add_local_python_source("modal_app")
converter = cpu_base_image.run_commands(
    "python -m pip install -r /opt/llama/requirements/requirements-convert_hf_to_gguf.txt"
).add_local_python_source("modal_app")
llama = llama_image.add_local_python_source("modal_app")
MAX_LEN = 512
WARMUP = 3
REPEATS = 60


@app.function(image=cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_dflash(small):
    from huggingface_hub import snapshot_download

    _, prompts = prepare.local((), small, False)
    snapshot_download(f"z-lab/{DRAFT}", revision=DRAFT_REVISION, local_dir=DRAFT_PATH,
                      allow_patterns=["*.json", "*.safetensors"])
    volume.commit()
    return prompts


def _convert(source, output, *flags):
    if output.is_file():
        return True
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(f".{uuid4().hex}.tmp")
    try:
        subprocess.run([sys.executable, "/opt/llama/convert_hf_to_gguf.py", str(source),
                        *flags, "--outtype", "bf16", "--outfile", str(tmp)], check=True)
        tmp.replace(output)
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"BF16 conversion failed for {output.name}: {error}")
        return False
    finally:
        tmp.unlink(missing_ok=True)
    volume.commit()
    return True


def _convert_target_and_draft(draft_path, draft_gguf, draft_label):
    from huggingface_hub import hf_hub_download

    volume.reload()
    precision = "bf16"
    target = _hf_path(TARGET)
    if not _convert(target, _gguf_path(TARGET, precision)):
        precision = "Q8_0"
        print("Using the official Q8_0 target.")
        fallback = _gguf_path(TARGET, precision)
        hf_hub_download(f"Qwen/{TARGET}-GGUF", fallback.name,
                        revision=GGUF_REVISIONS[TARGET], local_dir=fallback.parent)
        volume.commit()
    has_draft = _convert(draft_path, draft_gguf, "--target-model-dir", str(target))
    if not has_draft:
        print(f"Running llama.cpp plain only because the {draft_label} draft could not be converted.")
    return precision, has_draft


@app.function(image=converter, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def convert_dflash():
    return _convert_target_and_draft(DRAFT_PATH, DRAFT_GGUF, "DFlash")


def _check_prompts(prompts, small, limit, block_size, expected=None):
    expected = (2 if small else 16) if expected is None else expected
    if len(prompts) != expected:
        raise ValueError(f"Unexpected prompt count: {len(prompts)}")
    for prompt, _, ids in prompts:
        if len(ids) + limit + block_size - 1 > MAX_LEN:
            raise ValueError(f"Prompt {prompt} and padded generation exceed max_len={MAX_LEN}")


def _warm(name, call, require_replay):
    for _ in range(WARMUP):
        output = call()
    require_replay(name)
    return output


def _measure(sync, check_graphs, call):
    sync()
    start = perf_counter()
    call()
    sync()
    elapsed = 1000 * (perf_counter() - start)
    check_graphs()
    return elapsed


def _run_config(run_id, backend, draft_name, variant, prompts, limit, decoder, draft,
                generate_spec_fn, gen, eos, check_graphs, *, k=0, temperature=0.0,
                precision="bf16", record_seed=False):
    import torch
    from specdec import generate_plain

    rows = []
    for seed, (prompt, kind, ids) in enumerate(prompts):
        decoder.crop(0)
        torch.cuda.reset_peak_memory_stats()
        start_vram = torch.cuda.memory_allocated()
        gen.manual_seed(seed)
        if k:
            accepted = []
            output, stats = generate_spec_fn(decoder, draft, ids, limit, k, temperature,
                                             gen, eos, accepted_per_round=accepted)
            stats["accepted_histogram"] = dict(sorted(Counter(accepted).items()))
        else:
            output, stats = generate_plain(decoder, ids, limit, temperature, gen, eos)
        check_graphs()
        stats.update(decode_seconds=stats.pop("seconds"), start_vram_bytes=start_vram,
                     peak_vram_bytes=torch.cuda.max_memory_allocated())
        if not temperature:
            stats.update(token_ids=output)
            if record_seed:
                stats["seed"] = seed
            else:
                stats["first_mismatch"] = None
        rows.append(_row(backend, draft_name, precision, variant, k, temperature, prompt, kind,
                         len(output), stats))
    _save(run_id, backend, draft_name, variant, k, temperature, rows)
    return rows


def _replay_mismatches(run_id, target, prompts, reference, greedy, gen, eos, check_graphs,
                       replays=None):
    from specdec import generate_plain

    if replays is None:
        replays = {}
    for backend, draft_name, variant, k, rows in greedy:
        if rows is reference:
            continue
        changed = False
        for seed, ((prompt, _, ids), baseline, row) in enumerate(zip(prompts, reference, rows)):
            expected, actual = baseline["token_ids"], row["token_ids"]
            if expected == actual:
                continue
            position = next(i for i, (a, b) in enumerate(zip_longest(expected, actual)) if a != b)
            key = prompt, position
            if key not in replays:
                gaps = []
                plain, _ = generate_plain(target, ids, position + 1, 0, gen.manual_seed(seed),
                                          eos, logit_gaps=gaps)
                check_graphs()
                replay_changed = plain != expected[:position + 1]
                gap = gaps[position] if not replay_changed and position < len(gaps) else None
                replays[key] = replay_changed, gap
            replay_changed, gap = replays[key]
            if replay_changed:
                row["replay_changed"] = True
            row["first_mismatch"] = dict(
                position=position,
                plain_token=expected[position] if position < len(expected) else None,
                spec_token=actual[position] if position < len(actual) else None,
                plain_top2_logit_gap=gap,
            )
            changed = True
        if changed:
            _save(run_id, backend, draft_name, variant, k, 0.0, rows)
    return replays


@app.function(image=image, **{**gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def dflash_sweep(run_id, prompts, small=False):
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

    import torch
    from transformers import AutoModelForCausalLM

    from dflash import BLOCK_SIZE, DFlashDraft, DFlashTarget, generate_dflash
    from modal_fast import _graph_guards
    from specdec import HFModel, generate_plain

    limit = 32 if small else 128
    spec = [(15, 0.0)] if small else [(4, 0.0), (8, 0.0), (12, 0.0), (15, 0.0), (15, 0.8)]
    _check_prompts(prompts, small, limit, BLOCK_SIZE)

    volume.reload()
    compile_cache.reload()
    model = AutoModelForCausalLM.from_pretrained(
        _hf_path(TARGET), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda",
    )
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    layer_ids = json.loads((DRAFT_PATH / "config.json").read_text())["dflash_config"]["target_layer_ids"]
    gen = torch.Generator(device=model.device)
    sync = torch.cuda.synchronize

    with torch.inference_mode():
        eager = HFModel(model)
        target = DFlashTarget(model, layer_ids, MAX_LEN, compile=True)
        draft = DFlashDraft.from_pretrained(DRAFT_PATH, model, MAX_LEN, compile=True).eval()
        probe = torch.tensor(prompts[0][2], device=model.device)
        prefix, block = probe[:-BLOCK_SIZE], probe[-BLOCK_SIZE:]
        require_replay, check_graphs = _graph_guards(model.device)

        def run_target(call, ids):
            target.crop(len(prefix))
            return call(ids)

        sync()
        start = perf_counter()
        generate_plain(eager, probe, 16, 0, gen, eos)
        eager.crop(0)
        _, prefix_features = target.prefill_with_features(prefix)
        _warm("target.forward(1)", lambda: run_target(target.forward, block[:1]), require_replay)
        logits, features = _warm("target.verify(16)", lambda: run_target(target.verify, block),
                                 require_replay)
        seed_token = logits[-1].argmax().reshape(1)
        del logits

        def propose():
            draft.prefill(prefix_features)
            return draft.propose(seed_token, features)

        _warm("draft.propose(16 context rows)", propose, require_replay)
        sync()
        warmup_seconds = perf_counter() - start
        compile_cache.commit()
        greedy = []

        def config(backend, variant, k=0, temperature=0.0):
            decoder = eager if backend == "hf" else target
            rows = _run_config(run_id, backend, DRAFT, variant, prompts, limit, decoder, draft,
                               generate_dflash, gen, eos, check_graphs, k=k, temperature=temperature)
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
                draft_ms.append(_measure(sync, check_graphs, lambda: draft.propose(seed_token, features)))
            metrics = dict(draft=DRAFT, warmup_seconds=warmup_seconds, repeats=REPEATS,
                           cached_prefix_tokens=len(prefix), target_verify_wall_ms=median(target_ms),
                           draft_propose_wall_ms=median(draft_ms))
            _save(run_id, "hf-compiled", DRAFT, "metrics", 0, 0.0, [metrics])
            print(json.dumps(metrics))

            _replay_mismatches(run_id, target, prompts, reference, greedy, gen, eos, check_graphs)


def _llama_acceptance(k):
    prefix = "llamacpp:spec_decode_num_"
    values = dict(line.removeprefix(prefix).split() for line in _http("/metrics").splitlines()
                  if line.startswith(prefix))
    steps = int(values["drafts_total"])
    positions = [int(values.get(f'accepted_tokens_per_pos_total{{position="{i}"}}', 0)) for i in range(k)]
    return steps, *positions, 0


def _run_llama_spec(run_id, prompts, precision, has_draft, draft, draft_gguf, spec_type, ks, limit):
    volume.reload()
    binary = "/app/llama-server"
    version = subprocess.check_output([binary, "--version"], stderr=subprocess.STDOUT, text=True).strip()
    context = max(MAX_LEN, max(len(ids) for _, _, ids in prompts) + limit + max(16, max(ks) + 1))
    base = ["--model", str(_gguf_path(TARGET, precision)), "--gpu-layers", "all",
            "--fit", "off", "--ctx-size", str(context), "--parallel", "1", "-fa", "on",
            "--no-cache-prompt", "--host", "127.0.0.1", "--port", "8080", "--metrics"]
    for k in (0, *ks) if has_draft else (0,):
        flags = base
        if k:
            flags = base + ["--spec-type", spec_type, "-md", str(draft_gguf),
                            "--spec-draft-ngl", "all", "--spec-draft-n-max", str(k),
                            "--spec-draft-p-min", "0"]
        rows = []
        with _server(binary, flags):
            _completion(prompts[0][2], 16)
            previous = _llama_acceptance(k) if k else None
            for prompt, kind, ids in prompts:
                result = _completion(ids, limit)
                timings = result["timings"]
                tokens = timings["predicted_n"]
                stats = dict(decode_seconds=timings["predicted_ms"] / 1000,
                             prefill_seconds=timings["prompt_ms"] / 1000,
                             drafted=timings.get("draft_n", 0), accepted=timings.get("draft_n_accepted", 0),
                             rounds=tokens, token_ids=result["tokens"], llama_version=version,
                             llama_revision=LLAMA_REVISION, draft_gguf_available=has_draft)
                if k:
                    current = _llama_acceptance(k)
                    counts = [a - b for a, b in zip(current, previous)]
                    previous = current
                    stats["rounds"] = counts[0]
                    stats["accepted_histogram"] = {i: a - b for i, (a, b) in
                                                   enumerate(zip(counts, counts[1:])) if a != b}
                rows.append(_row("llama.cpp", draft, precision, "spec" if k else "plain", k,
                                 0.0, prompt, kind, tokens, stats))
        if k and not any(row["drafted"] for row in rows):
            raise RuntimeError(f"llama.cpp / {draft} / K={k} drafted no tokens")
        _save(run_id, "llama.cpp", draft, "spec" if k else "plain", k, 0.0, rows)


@app.function(image=llama, **gpu_options)
def llama_dflash(run_id, prompts, precision, has_draft, small=False):
    limit = 32 if small else 128
    ks = (15,) if small else (8, 15)
    _run_llama_spec(run_id, prompts, precision, has_draft, DRAFT, DRAFT_GGUF,
                    "draft-dflash", ks, limit)


def _run_benchmark(prefix, small, backend, prepare_fn, hf_fn, convert_fn, llama_fn, label):
    if backend not in ("both", "hf", "llama"):
        raise ValueError("Choose a backend: both, hf or llama")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{prefix}-{'smoke-' if small else ''}{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    prompts = prepare_fn.remote(small)
    errors = []
    try:
        if backend != "llama":
            try:
                hf_fn.remote(run_id, prompts, small)
            except Exception as error:
                errors.append(error)
        if backend != "hf":
            try:
                precision, has_draft = convert_fn.remote()
                llama_fn.remote(run_id, prompts, precision, has_draft, small)
            except Exception as error:
                errors.append(error)
    finally:
        _download_results(run_id, local)
    if errors:
        raise ExceptionGroup(f"{label} benchmark failures", errors)


def _run(small, backend):
    _run_benchmark("dflash", small, backend, prepare_dflash, dflash_sweep,
                   convert_dflash, llama_dflash, "DFlash")


@app.local_entrypoint()
def main(backend: str = "both"):
    _run(False, backend)


@app.local_entrypoint()
def smoke(backend: str = "hf"):
    _run(True, backend)
