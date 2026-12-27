import json
import os
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

import modal

from modal_app import DATA, DRAFTS, ROOT, TARGET, _hf_path, hf_image, volume


app = modal.App("spec-decoding-profile")
image = hf_image.add_local_python_source("modal_app").add_local_file(
    ROOT / "bench" / "prompts.json", "/root/prompts.json"
)
GPU_OPTIONS = dict(image=image, gpu="L4", volumes={str(DATA): volume}, retries=0, timeout=900)
WARMUP = 5
REPEATS = 60
TRACE_REPEATS = 10
FORWARD_SCOPE = "cached_forward"
PROMPT_TOKENS = 64
NEW_TOKENS = 64


def _summary(values):
    return dict(median=median(values), p90=quantiles(values, n=10, method="inclusive")[-1])


def _sample(operation, sync, *, before=None, after=None):
    dispatch, wall = [], []
    for i in range(WARMUP + REPEATS):
        if before is not None:
            before()
        sync()
        start = perf_counter()
        value = operation()
        dispatched = perf_counter()
        sync()
        finished = perf_counter()
        del value
        if after is not None:
            after()
        if i >= WARMUP:
            dispatch.append((dispatched - start) * 1000)
            wall.append((finished - start) * 1000)
    return dict(dispatch_ms=_summary(dispatch), wall_ms=_summary(wall))


def _kernel_stats(events):
    scopes = [event for event in events if event.get("ph") == "X"
              and event.get("cat") == "user_annotation"
              and event.get("name") == FORWARD_SCOPE]
    kernels = [(event["ts"], event["dur"]) for event in events
               if event.get("ph") == "X" and event.get("cat") == "kernel"]
    if len(scopes) != TRACE_REPEATS:
        raise RuntimeError(f"Expected {TRACE_REPEATS} forward scopes, got {len(scopes)}")
    busy, counts = [], []
    for scope in scopes:
        start = scope["ts"]
        end = start + scope["dur"]
        durations = [duration for ts, duration in kernels if start <= ts < end]
        if not durations:
            raise RuntimeError("No CUDA kernels recorded for a cached forward")
        busy.append(sum(durations) / 1000)
        counts.append(len(durations))
    return dict(gpu_busy_ms=_summary(busy), kernels_per_forward=_summary(counts))


def _profile_forward(model, tokens, sync):
    from torch.profiler import ProfilerActivity, profile, record_function

    length = model.length

    def forward():
        return model.forward(tokens)

    def crop():
        model.crop(length)

    timings = _sample(forward, sync, after=crop)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(TRACE_REPEATS):
            sync()
            with record_function(FORWARD_SCOPE):
                logits = forward()
                sync()
            del logits
            crop()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "trace.json"
        trace.export_chrome_trace(str(path))
        with path.open() as file:
            timings.update(_kernel_stats(json.load(file)["traceEvents"]))
    return timings


def _draft_ops(draft, target, probe, generator, sync):
    import torch

    from specdec import _prob, accept

    length, target_length = draft.length, target.length
    logits = draft.forward(probe)[0]
    draft.crop(length)
    proposed = logits.argmax().reshape(1)
    q = _prob(logits, 0)[None]
    p = _prob(target.forward(torch.cat((probe, proposed))), 0)
    target.crop(target_length)

    def argmax():
        return logits.argmax().reshape(1)

    def extend_cache():
        draft.forward(probe)

    return {
        "_prob": _sample(lambda: _prob(logits, 0), sync)["wall_ms"],
        "argmax": _sample(argmax, sync)["wall_ms"],
        "crop": _sample(lambda: draft.crop(length), sync, before=extend_cache)["wall_ms"],
        "accept": _sample(lambda: accept(p, q, proposed, generator), sync)["wall_ms"],
    }


def _generation(target, drafts, prompt, generator):
    from specdec import generate_plain, generate_spec

    # Ignore EOS so every configuration decodes exactly the same token budget.
    eos_ids = set()

    def row(draft, k, output, stats):
        return dict(draft=draft, k=k, tokens=len(output), **stats,
                    seconds_per_round=stats["seconds"] / stats["rounds"])

    results = [row(None, 0, *generate_plain(target, prompt, NEW_TOKENS, 0, generator, eos_ids))]
    for name, draft in drafts.items():
        for k in (2, 8):
            generator.manual_seed(0)
            results.append(row(name, k, *generate_spec(
                target, draft, prompt, NEW_TOKENS, k, 0, generator, eos_ids
            )))
    return results


def _run_profile(cpu_label):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from specdec import HFModel

    cpu_model = next((line.partition(":")[2].strip()
                      for line in Path("/proc/cpuinfo").read_text().splitlines()
                      if line.partition(":")[0].strip() == "model name"), None)
    tokenizer = AutoTokenizer.from_pretrained(_hf_path(TARGET), local_files_only=True)
    text = "Explain why the time needed to decode a token can differ between language models. "
    prompt = torch.tensor(tokenizer(text * 8, truncation=True, max_length=PROMPT_TOKENS,
                                    add_special_tokens=False).input_ids, device="cuda")
    models = {name: HFModel(AutoModelForCausalLM.from_pretrained(
        _hf_path(name), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda",
    )) for name in (TARGET, *DRAFTS)}
    generator = torch.Generator(device="cuda").manual_seed(0)
    sync = torch.cuda.synchronize
    target = models[TARGET]
    drafts = {name: models[name] for name in DRAFTS}
    with torch.inference_mode():
        for model in models.values():
            model.prefill(prompt)
        forwards = [dict(model=name, new_tokens=count,
                         **_profile_forward(model, prompt[:count], sync))
                    for name, model in models.items()
                    for count in ((1, 3, 5, 9) if name == TARGET else (1,))]
        draft_ops = {name: _draft_ops(draft, target, prompt[:1], generator, sync)
                     for name, draft in drafts.items()}
        generator.manual_seed(0)
        generation = _generation(target, drafts, prompt, generator)
    return dict(cpu_label=cpu_label, cpu_count=os.cpu_count(), cpu_model=cpu_model,
                torch_num_threads=torch.get_num_threads(), prompt_tokens=prompt.numel(),
                temperature=0, forwards=forwards, draft_ops=draft_ops, generation=generation)


@app.function(**GPU_OPTIONS)
def profile(cpu_label):
    return _run_profile(cpu_label)


@app.function(cpu=8, **GPU_OPTIONS)
def profile_cpu8(cpu_label):
    return _run_profile(cpu_label)


def _print_table(result):
    def pair(stats, digits=3):
        return f"{stats['median']:.{digits}f}/{stats['p90']:.{digits}f}"

    print(f"\n{result['cpu_label']} | {result['cpu_model']} | os.cpu_count {result['cpu_count']}"
          f" | torch threads {result['torch_num_threads']} | median/p90")
    print(f"{'Cached forward':<18} {'n':>2} {'Dispatch ms':>15} {'Wall ms':>15}"
          f" {'GPU busy ms':>15} {'Kernels':>15}")
    for row in result["forwards"]:
        print(f"{row['model']:<18} {row['new_tokens']:>2} {pair(row['dispatch_ms']):>15}"
              f" {pair(row['wall_ms']):>15} {pair(row['gpu_busy_ms']):>15}"
              f" {pair(row['kernels_per_forward'], 1):>15}")
    print(f"{'Draft ops (ms)':<18} {'_prob':>15} {'argmax':>15} {'crop':>15} {'accept':>15}")
    for name, timings in result["draft_ops"].items():
        print(f"{name:<18}" + "".join(f" {pair(stats):>15}" for stats in timings.values()))
    print(f"{'Generation':<18} {'K':>2} {'Rounds':>7} {'Tokens':>7} {'s/round':>10}")
    for row in result["generation"]:
        print(f"{row['draft'] or 'plain':<18} {row['k']:>2} {row['rounds']:>7}"
              f" {row['tokens']:>7} {row['seconds_per_round']:>10.4f}")


@app.local_entrypoint()
def main():
    path = ROOT / "results" / "profile.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, run in (("default", profile), ("cpu=8", profile_cpu8)):
        results[label] = run.remote(label)
        path.write_text(json.dumps(results, indent=2) + "\n")
    for result in results.values():
        _print_table(result)
