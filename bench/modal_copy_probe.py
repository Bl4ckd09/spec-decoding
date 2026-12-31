import json
import os
import random
from datetime import datetime, timezone
from statistics import median
from uuid import uuid4

import modal

from modal_app import (DATA, HF_REVISIONS, ROOT, TARGET, _download_results, _encode,
                       _hf_path, gpu_options, volume)
from modal_dflash import CACHE, _measure, _warm
from modal_dspark import (DRAFT, DRAFT_PATH, DRAFT_REVISION, compile_cache,
                          cpu as dspark_cpu, image as dspark_image)
from modal_repeat import _load_and_warm


app = modal.App("spec-decoding-copy-probe")
MAX_LEN = 2048
MAX_NEW = 1024
K = 7
STEP_REPEATS = 20
SAVE_EVERY = 10
EDITS = "/opt/edits.json"
CHECK_SIZES = (8, 17, 33)

cpu = (
    dspark_cpu
    .add_local_python_source("modal_dflash", "modal_dspark", "modal_repeat")
    .add_local_file(ROOT / "bench" / "edits.json", EDITS)
)
image = dspark_image.add_local_python_source("modal_dspark", "modal_repeat")
copy_gpu_options = {
    **gpu_options,
    "gpu": "L4",
    "timeout": 3600,
    "retries": 0,
    "single_use_containers": True,
    "max_containers": 1,
}


def edit_prompt(problem):
    return (
        "Edit the code below as instructed. Return the complete edited code in one "
        "code block, with no explanation.\n"
        "\n"
        f"Instruction: {problem['instruction']}\n"
        "\n"
        f"```python\n{problem['before']}\n```"
    )


def accept_at(target, draft, prompt_ids, answer_ids):
    import torch

    answer = list(answer_ids)
    if not answer:
        return []
    ids = torch.as_tensor(list(prompt_ids) + answer, device=target.device, dtype=torch.long)
    target.crop(0)
    _, features = target.prefill_with_features(ids)
    prompt_len = len(prompt_ids)
    draft.prefill(features[:prompt_len])
    context = features[:0]
    counts = []
    for t, token in enumerate(answer):
        seed = torch.tensor([token], device=target.device, dtype=torch.long)
        proposed = draft.propose(seed, context, return_logits=False).tolist()
        matched = 0
        for offset, value in enumerate(proposed):
            nxt = t + 1 + offset
            if nxt >= len(answer) or value != answer[nxt]:
                break
            matched += 1
        counts.append(matched)
        context = features[prompt_len + t:prompt_len + t + 1]
    return counts


def _edits_path():
    remote = EDITS
    if os.path.isfile(remote):
        return remote
    return str(ROOT / "bench" / "edits.json")


def _save_probe(run_id, payload):
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "probe.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload) + "\n")
    tmp.replace(path)
    volume.commit()


def _select_problems(n):
    from pathlib import Path

    problems = json.loads(Path(_edits_path()).read_text())["problems"]
    encoded = _encode([(p["id"], p["name"], edit_prompt(p)) for p in problems])
    kept = []
    left_out = 0
    for problem, (_, _, ids) in zip(problems, encoded):
        ids = list(ids)
        if len(ids) + MAX_NEW + 40 <= MAX_LEN:
            kept.append(dict(id=problem["id"], name=problem["name"], prompt_ids=ids))
        else:
            left_out += 1
    print(f"Left out {left_out} prompts")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    take = min(n, len(kept))
    picked = random.Random(0).sample(kept, take)
    picked.sort(key=lambda row: int(row["id"]))
    return picked


@app.function(image=cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_copy(n: int = 50):
    from huggingface_hub import snapshot_download

    volume.reload()
    snapshot_download(f"Qwen/{TARGET}", revision=HF_REVISIONS[TARGET],
                      local_dir=_hf_path(TARGET),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    snapshot_download(f"deepseek-ai/{DRAFT}", revision=DRAFT_REVISION,
                      local_dir=DRAFT_PATH, allow_patterns=["*.json", "*.safetensors"])
    volume.commit()
    return _select_problems(n)


def _time_checks(model, layers, prompt_ids, sync):
    import torch
    from dflash import DFlashTarget
    from modal_fast import _graph_guards

    ids = list(prompt_ids)
    need = max(CHECK_SIZES) + 1
    if len(ids) < need:
        ids = (ids * ((need // max(len(ids), 1)) + 1))[:need]
    probe = torch.tensor(ids, device=model.device)
    step_ms = {}
    for size in CHECK_SIZES:
        target = DFlashTarget(model, layers, MAX_LEN, compile=True, block_size=size)
        prefix, block = probe[:-size], probe[-size:]
        require_replay, check_graphs = _graph_guards(model.device)
        target.crop(0)
        target.prefill_with_features(prefix)

        def run(target=target, prefix=prefix, block=block):
            target.crop(len(prefix))
            return target.verify(block)

        _warm(f"copy target.verify({size})", run, require_replay)
        samples = [_measure(sync, check_graphs, run) for _ in range(STEP_REPEATS)]
        step_ms[f"check_{size}"] = median(samples)
        del target
        torch.cuda.empty_cache()
    return step_ms, probe


def _run_probe(run_id, problems, cache_vol):
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

    import torch
    from transformers import AutoTokenizer

    from dspark import generate_dspark

    volume.reload()
    cache_vol.reload()
    warm_prompts = [(problems[0]["id"], problems[0]["name"], problems[0]["prompt_ids"])]
    _eager, target, draft, gen, eos, check_graphs, warmup_seconds = _load_and_warm(
        warm_prompts, "bf16", cache_vol, max_len=MAX_LEN
    )
    print(f"warmup: {warmup_seconds:.1f}s")
    tokenizer = AutoTokenizer.from_pretrained(_hf_path(TARGET), local_files_only=True)
    rows = []
    payload = dict(k=K, max_new=MAX_NEW, max_len=MAX_LEN, problems=rows, step_ms=None)

    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            for index, problem in enumerate(problems):
                prompt_ids = list(problem["prompt_ids"])
                accepted = []
                target.crop(0)
                draft_ids, stats = generate_dspark(
                    target, draft, prompt_ids, MAX_NEW, K, 0.0, gen, eos,
                    accepted_per_round=accepted,
                )
                check_graphs()
                answer_ids = list(draft_ids)
                counts = accept_at(target, draft, prompt_ids, answer_ids)
                text = tokenizer.decode(answer_ids, skip_special_tokens=True)
                truncated = (not answer_ids) or (answer_ids[-1] not in eos)
                rows.append(dict(
                    id=problem["id"],
                    name=problem["name"],
                    prompt_ids=prompt_ids,
                    answer_ids=answer_ids,
                    accepted_per_round=accepted,
                    accept_at=counts,
                    stats=stats,
                    text=text,
                    truncated=truncated,
                ))
                if (index + 1) % SAVE_EVERY == 0 or index + 1 == len(problems):
                    payload["problems"] = rows
                    _save_probe(run_id, payload)
                    print(f"saved {index + 1}/{len(problems)}")

        sync = torch.cuda.synchronize
        model = target.model
        layers = target.target_layer_ids
        step_ms, probe = _time_checks(model, layers, problems[0]["prompt_ids"], sync)
        from modal_fast import _graph_guards

        require_replay, check_graphs = _graph_guards(model.device)
        prefix_len = max(len(probe) - 8, 1)
        prefix, block = probe[:prefix_len], probe[prefix_len:prefix_len + 8]
        if block.numel() < 1:
            block = probe[-1:]
        target.crop(0)
        _, prefix_features = target.prefill_with_features(prefix)
        logits, features = target.verify(block if block.numel() <= 8 else block[:8])
        seed_token = logits[-1].argmax().reshape(1)
        del logits

        def propose():
            return draft.propose(seed_token, features, return_logits=False)

        def plain():
            target.crop(len(prefix))
            return target.forward(block[:1])

        def warm_propose():
            draft.prefill(prefix_features)
            return propose()

        _warm("copy draft.propose", warm_propose, require_replay)
        draft_samples = []
        for _ in range(STEP_REPEATS):
            draft.prefill(prefix_features)
            draft_samples.append(_measure(sync, check_graphs, propose))
        step_ms["draft"] = median(draft_samples)
        _warm("copy target.forward(1)", plain, require_replay)
        step_ms["plain"] = median(
            [_measure(sync, check_graphs, plain) for _ in range(STEP_REPEATS)]
        )
        payload["problems"] = rows
        payload["step_ms"] = step_ms
        _save_probe(run_id, payload)
        print(json.dumps(step_ms))


@app.function(image=image, **{**copy_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def copy_probe(run_id: str, problems: list):
    _run_probe(run_id, problems, compile_cache)


@app.local_entrypoint()
def main(n: int = 50):
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"copy-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    problems = prepare_copy.remote(n)
    try:
        copy_probe.remote(run_id, problems)
    finally:
        _download_results(run_id, local)
