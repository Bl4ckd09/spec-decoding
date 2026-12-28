import json
import os
from datetime import datetime, timezone
from uuid import uuid4

import modal

from modal_app import DATA, ROOT, _download_results, gpu_options, volume
from modal_copy_probe import edit_prompt
from modal_dflash import CACHE, WARMUP
from modal_dspark import compile_cache, cpu as dspark_cpu, image as dspark_image
from modal_edit_models import (MODELS, end_token_ids, load_lookup_problems, model_path,
                               model_ready)


app = modal.App("spec-decoding-copy-large")
MODEL = "Qwen2.5-Coder-32B-Instruct"
MAX_LEN = 2048
MAX_NEW = 1024
RUNS = ("copy4", "copy1", "plain", "copy1", "copy4")
MIN_MATCH = {"copy4": 4, "copy1": 1, "plain": None}
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.jinja"]

cpu = dspark_cpu.add_local_python_source(
    "modal_dspark", "modal_repeat", "modal_copy_probe", "modal_edit_models",
)
image = dspark_image.add_local_python_source(
    "modal_dspark", "modal_repeat", "modal_copy_probe", "modal_edit_models", "lookup",
)
copy_gpu_options = {
    **gpu_options,
    "gpu": "H100",
    "timeout": 3000,
    "retries": 0,
    "single_use_containers": True,
    "max_containers": 1,
}


def _validate_args(folder, n):
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    problems = load_lookup_problems(folder)
    if n > len(problems):
        raise ValueError(f"n must be <= {len(problems)}, got {n}")
    return problems[:n]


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
        ids = torch.tensor(list(prompt) + list(plain[:pos]), device=target.device, dtype=torch.long)
        target.crop(0)
        logits = target.prefill(ids)
        top = logits.float().topk(2).values
        gap = float(top[0] - top[1])
        max_gap = gap if max_gap is None else max(max_gap, gap)
    return dict(n_differ=n_differ, max_gap=max_gap)


def _warm_lengths(target, prompt_ids):
    import torch
    from lookup import COPY_BLOCK
    from modal_fast import _graph_guards

    with torch.inference_mode():
        ids = list(prompt_ids)
        need = COPY_BLOCK + 1
        if len(ids) < need:
            ids = (ids * ((need // max(len(ids), 1)) + 1))[:need]
        probe = torch.tensor(ids, device=target.device)
        require_replay, check_graphs = _graph_guards(target.device)
        for length in (1, COPY_BLOCK):
            prefix, block = probe[:-length], probe[-length:]
            target.crop(0)
            target.prefill(prefix)
            for _ in range(WARMUP):
                target.crop(len(prefix))
                target.forward(block)
            require_replay(f"target, length {length}")
        return check_graphs


@app.function(image=cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare():
    from huggingface_hub import snapshot_download

    volume.reload()
    path = model_path(MODEL)
    if model_ready(path):
        print(f"{MODEL} already complete at {path}")
        return str(path)
    snapshot_download(
        f"Qwen/{MODEL}",
        revision=MODELS[MODEL],
        local_dir=path,
        allow_patterns=ALLOW,
    )
    volume.commit()
    return str(path)


@app.function(image=image, **{**copy_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def run(run_id: str, problems: list):
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lookup import COPY_BLOCK, generate_copy
    from specdec import StaticHFModel, generate_plain

    volume.reload()
    compile_cache.reload()
    path = model_path(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    rows = []
    for problem in problems:
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": edit_prompt(problem)}],
            tokenize=True,
            add_generation_prompt=True,
        )
        prompt_ids = list(prompt_ids)
        if len(prompt_ids) + MAX_NEW + COPY_BLOCK > MAX_LEN:
            raise ValueError(
                f"Prompt {problem['id']} + {MAX_NEW} + {COPY_BLOCK} exceeds max_len={MAX_LEN}"
            )
        rows.append(dict(id=str(problem["id"]), prompt_ids=prompt_ids))

    net = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda",
    )
    net.eval()
    eos = set(end_token_ids(net.generation_config, tokenizer))
    with torch.inference_mode():
        target = StaticHFModel(net, MAX_LEN, (1, COPY_BLOCK))
    gen = torch.Generator(device=target.device)
    check_graphs = _warm_lengths(target, rows[0]["prompt_ids"])
    compile_cache.commit()

    gpu_name = torch.cuda.get_device_name()
    config = dict(max_new=MAX_NEW, max_len=MAX_LEN, temperature=0.0, copy_block=COPY_BLOCK,
                  n=len(rows), gpu="H100")
    payloads = {}
    outputs = {name: [] for name in ("plain", "copy4", "copy1")}

    def payload_for(name):
        repeats = outputs[name]
        first = repeats[0]
        problems_out = []
        for row, token_ids in zip(rows, first["outputs"]):
            end = next((i for i, token in enumerate(token_ids) if token in eos), None)
            problems_out.append(dict(
                id=row["id"],
                text=tokenizer.decode(token_ids, skip_special_tokens=True),
                token_ids=token_ids,
                n_tokens=len(token_ids),
                truncated=end is None,
            ))
        identical = all(rep["outputs"] == first["outputs"] for rep in repeats)
        payload = dict(
            model=MODEL,
            revision=MODELS[MODEL],
            variant=name,
            min_match=MIN_MATCH[name],
            gpu_name=gpu_name,
            config=config,
            peak_memory_bytes=max(rep["peak_memory_bytes"] for rep in repeats),
            problems=problems_out,
            runs=[dict(stats=rep["stats"], accepted_per_round=rep["accepted_per_round"])
                  for rep in repeats],
            identical=identical,
        )
        if name != "plain" and outputs["plain"]:
            payload["compare"] = _compare(
                outputs["plain"][0]["outputs"], first["outputs"],
                [row["prompt_ids"] for row in rows], target,
            )
        return payload

    with torch.inference_mode():
        with torch.compiler.set_stance("fail_on_recompile"):
            for kind in RUNS:
                torch.cuda.reset_peak_memory_stats()
                run_outputs, stats, rounds = [], [], []
                for index, row in enumerate(rows):
                    target.crop(0)
                    if kind == "plain":
                        token_ids, row_stats = generate_plain(
                            target, row["prompt_ids"], MAX_NEW, 0.0, gen, eos,
                        )
                        accepted = None
                    else:
                        accepted = []
                        token_ids, row_stats = generate_copy(
                            target, row["prompt_ids"], MAX_NEW, eos,
                            min_match=MIN_MATCH[kind], accepted_per_round=accepted,
                        )
                    check_graphs()
                    row_stats["tokens"] = len(token_ids)
                    run_outputs.append(token_ids)
                    stats.append(row_stats)
                    rounds.append(accepted)
                    if (index + 1) % 10 == 0 or index + 1 == len(rows):
                        print(f"{kind} {index + 1}/{len(rows)}", flush=True)
                outputs[kind].append(dict(
                    outputs=run_outputs, stats=stats, accepted_per_round=rounds,
                    peak_memory_bytes=torch.cuda.max_memory_allocated(),
                ))
                payloads[kind] = payload_for(kind)
                _save(run_id, kind, payloads[kind])
                if kind == "plain":
                    for name in ("copy4", "copy1"):
                        if outputs[name]:
                            payloads[name] = payload_for(name)
                            _save(run_id, name, payloads[name])
    compile_cache.commit()
    return payloads


@app.local_entrypoint()
def main(folder: str, n: int = 50):
    problems = _validate_args(folder, n)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"copy-large-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    prepare.remote()
    try:
        run.remote(run_id, problems)
    finally:
        _download_results(run_id, local)
