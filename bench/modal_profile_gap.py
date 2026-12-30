"""Compare where one plain decode step spends its time in vLLM and in ours, on one H100."""
import gzip
import json
import os
import shutil
import subprocess
import traceback
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from modal_app import DATA, ROOT, TARGET, _hf_path, volume
from modal_batch import (_cycle_prompts, _fill_rows, batch_cpu, batch_gpu_options,
                         load_and_warm_batch, prepare_batch)
from modal_copy_large import _save
from modal_dflash import CACHE, MAX_LEN
from modal_dspark import compile_cache
from modal_race import vllm_env
from modal_race_batch import MODULES, _collect, _folder, image as race_image
from report_profile_gap import DELAY, STEP_MARK, STEPS, analyse, step_marks, time_steps

app = modal.App("spec-decoding-profile-gap")
WORKER = "/opt/race/profile_vllm.py"
EXTRA = ("modal_race_batch", "report_profile_gap")
image = (
    race_image.add_local_python_source(*EXTRA)
    .add_local_file(ROOT / "bench" / "profile_vllm.py", WORKER)
    .add_local_file(ROOT / "bench" / "report_profile_gap.py", "/opt/race/report_profile_gap.py")
)


@app.function(image=batch_cpu.add_local_python_source(*MODULES, *EXTRA), volumes={str(DATA): volume},
              timeout=3600, memory=32768)
def prepare():
    return prepare_batch.local()


def _part(run_id, name, record, work, failed):
    """Run one part and save what it measured, also when it fails."""
    try:
        work(record)
    except Exception as error:
        traceback.print_exc()
        record["error"] = f"{type(error).__name__}: {error}"[:600]
        failed.append(name)
    _save(run_id, name, record)


def _events(path):
    with gzip.open(path, "rt") as file:
        return json.load(file)["traceEvents"]


def _vllm(record, tokens, traces):
    job, out = Path("/tmp/vllm-job.json"), Path("/tmp/vllm.json")
    folder = traces / "vllm"
    folder.mkdir(parents=True, exist_ok=True)
    job.write_text(json.dumps(dict(model_path=str(_hf_path(TARGET)), max_len=MAX_LEN,
                                   slots=len(tokens), prompts=tokens, trace_dir=str(folder))))
    done = subprocess.run(["/opt/vllm/bin/python", WORKER, str(job), str(out)],
                          env=vllm_env(os.environ), cwd="/tmp")
    if out.is_file():
        record.update(json.loads(out.read_text()))
    if done.returncode or not out.is_file():
        raise RuntimeError(f"vLLM worker failed with exit code {done.returncode}")
    [path] = folder.glob("*rank0*.pt.trace.json.gz")
    events = _events(path)
    record.update(trace=str(path), annotations=dict(Counter(step_marks(events))),
                  profile=analyse(events, STEPS))


def _rounds(target, pending, lengths, prompt_lengths, count, mark=nullcontext):
    """`count` plain rounds as `generate_batch` runs them."""
    import torch

    zeros = [0] * len(pending)
    for _ in range(count):
        with mark():
            seeds, positions, _, _ = torch.tensor(
                [pending, lengths, prompt_lengths, zeros], device=target.device,
                dtype=torch.long).unbind(0)
            width = max(lengths) + 1 if target._compiled is None else None
            logits, _ = target.step(seeds[:, None], positions[:, None], width=width)
            pending = logits[:, 0].argmax(-1).tolist()
            lengths = [length + 1 for length in lengths]
    return pending, lengths


def _trace(record, loaded, rows, target, path):
    from torch.profiler import ProfilerActivity, profile, record_function

    seeds, _, lengths, _ = _fill_rows(target, loaded["batch_draft"], loaded["single_target"],
                                      loaded["single_draft"], rows, len(rows))
    prompt_lengths = lengths.tolist()
    pending, lengths = _rounds(target, seeds.tolist(), prompt_lengths, prompt_lengths, DELAY)
    loaded["sync"]()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        _rounds(target, pending, lengths, prompt_lengths, STEPS,
                lambda: record_function(STEP_MARK))
        loaded["sync"]()
    with TemporaryDirectory() as directory:
        raw = Path(directory) / "trace.json"
        trace.export_chrome_trace(str(raw))
        with raw.open("rb") as source, gzip.open(path, "wb") as packed:
            shutil.copyfileobj(source, packed)
    record.update(trace=str(path), delay_iterations=DELAY, profile=analyse(_events(path), STEPS))


@app.function(image=image, **{**batch_gpu_options, "gpu": "H100", "timeout": 5400,
                              "volumes": {str(DATA): volume, CACHE: compile_cache}})
def profile_gap(run_id: str, prompts: list, slots: int, vllm: bool = True):
    volume.reload()
    traces = DATA / "traces" / run_id
    traces.mkdir(parents=True, exist_ok=True)
    rows = _cycle_prompts(prompts, slots)
    tokens = [list(ids) for _, _, ids in rows]
    failed, loaded = [], {}
    if vllm:
        _part(run_id, "vllm", {}, lambda record: _vllm(record, tokens, traces), failed)

    def compiled(record):
        loaded.update(load_and_warm_batch(prompts, slots, False, "bf16", compile_cache,
                                          warm_prefill=True, grouped=True))
        from batch import generate_batch

        torch, target = loaded["torch"], loaded["batch_target"]
        record.update(torch=torch.__version__, gpu_name=torch.cuda.get_device_name(), slots=slots)

        def answer(count):
            _, stats = generate_batch(target, loaded["single_target"], tokens, count, set(),
                                      batch_prefill=True)
            loaded["check_graphs"]()
            return stats["total_seconds"]

        with torch.inference_mode():
            with torch.compiler.set_stance("fail_on_recompile"):
                record.update(time_steps(answer))
            print(f"ours {record['step_ms']:.2f} ms per step", flush=True)
            _trace(record, loaded, rows, target, traces / "ours-compiled.json.gz")
            loaded["check_graphs"]()

    def eager(record):
        torch, target = loaded["torch"], loaded["batch_target"]
        record.update(torch=torch.__version__, gpu_name=torch.cuda.get_device_name(), slots=slots)
        # The same weights and cache, on the uncompiled path of `BatchTarget.step`.
        target._compiled = None
        with torch.inference_mode():
            _trace(record, loaded, rows, target, traces / "ours-eager.json.gz")

    _part(run_id, "ours-compiled", {}, compiled, failed)
    if loaded:
        _part(run_id, "ours-eager", {}, eager, failed)
    if failed:
        raise RuntimeError(f"Profile parts failed: {failed}")


@app.local_entrypoint()
def main(slots: int = 128, vllm: bool = True):
    run_id, local = _folder("profile-gap")
    prompts = prepare.remote()
    try:
        profile_gap.remote(run_id, prompts, slots, vllm)
    finally:
        _collect(run_id, local)
