import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import modal

from modal_app import DATA, ROOT, _download_results, gpu_options, volume
from modal_copy_probe import edit_prompt
from modal_dspark import cpu as dspark_cpu, image as dspark_image


app = modal.App("spec-decoding-edit-models")
MODELS = {
    "Qwen2.5-Coder-32B-Instruct": "381fc969f78efac66bc87ff7ddeadb7e73c218a7",
    "Qwen3-Coder-30B-A3B-Instruct": "b2cff646eb4bb1d68355c01b18ae02e7cf42d120",
}
ORG = "Qwen"
MAX_NEW = 1024
BATCH = 8
EDITS = "/opt/edits.json"
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.jinja"]

cpu = (
    dspark_cpu
    .add_local_python_source("modal_dflash", "modal_dspark", "modal_repeat", "modal_copy_probe")
    .add_local_file(ROOT / "bench" / "edits.json", EDITS)
)
image = dspark_image.add_local_python_source(
    "modal_dspark", "modal_repeat", "modal_copy_probe",
)
edit_gpu_options = {
    **gpu_options,
    "gpu": "H100",
    "timeout": 2400,
    "retries": 0,
    "single_use_containers": True,
    "max_containers": 1,
}


def parse_models(models=""):
    if not str(models).strip():
        return list(MODELS)
    names = [item.strip() for item in str(models).split(",") if item.strip()]
    if not names:
        return list(MODELS)
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        raise ValueError(f"Unknown model {unknown[0]!r}; expected one of {tuple(MODELS)}")
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate model in {names}")
    return names


def model_path(model):
    return DATA / "hf" / model / MODELS[model]


def model_ready(path):
    path = Path(path)
    if not (path / "config.json").is_file() or not (path / "tokenizer_config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        files = set(json.loads(index.read_text()).get("weight_map", {}).values())
        return bool(files) and all((path / name).is_file() for name in files)
    return (path / "model.safetensors").is_file()


def greedy_config(generation_config):
    cfg = copy.deepcopy(generation_config)
    cfg.do_sample = False
    cfg.temperature = None
    cfg.top_p = None
    cfg.top_k = None
    cfg.repetition_penalty = 1.0
    if hasattr(cfg, "min_p"):
        cfg.min_p = None
    if hasattr(cfg, "num_beams"):
        cfg.num_beams = 1
    return cfg


def end_token_ids(generation_config, tokenizer):
    eos = generation_config.eos_token_id
    ids = [eos] if isinstance(eos, int) else list(eos or [])
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    return list(dict.fromkeys(ids))


def prepare_greedy(net, tokenizer):
    eos_ids = set(end_token_ids(net.generation_config, tokenizer))
    gen_cfg = greedy_config(net.generation_config)
    net.generation_config = gen_cfg
    kwargs = dict(
        generation_config=gen_cfg,
        max_new_tokens=MAX_NEW,
        eos_token_id=sorted(eos_ids),
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
        use_model_defaults=False,
    )
    effective, _unused = net._prepare_generation_config(
        gen_cfg,
        False,
        max_new_tokens=MAX_NEW,
        eos_token_id=kwargs["eos_token_id"],
        pad_token_id=kwargs["pad_token_id"],
        use_cache=True,
    )
    if effective.do_sample or effective.repetition_penalty != 1.0:
        raise RuntimeError(
            "effective generation config is not greedy: "
            f"do_sample={effective.do_sample} repetition_penalty={effective.repetition_penalty}"
        )
    return eos_ids, kwargs, effective


def load_lookup_problems(folder):
    folder = Path(folder)
    path = folder / "edits.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}")
    payload = json.loads(path.read_text())
    prompts = payload.get("prompts") or []
    ids = [str(row["id"]) for row in prompts]
    if len(ids) != 50:
        raise ValueError(f"{path} must have 50 problem ids, got {len(ids)}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate problem ids in {path}")
    local = ROOT / "bench" / "edits.json"
    remote = Path(EDITS)
    source = remote if remote.is_file() else local
    by_id = {str(row["id"]): row for row in json.loads(source.read_text())["problems"]}
    missing = [pid for pid in ids if pid not in by_id]
    if missing:
        raise ValueError(f"Problem ids missing from edits.json: {missing}")
    return [dict(id=pid, instruction=by_id[pid]["instruction"], before=by_id[pid]["before"])
            for pid in ids]


def _save(run_id, model, payload):
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{model}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload) + "\n")
    tmp.replace(path)
    volume.commit()


@app.function(image=cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare(model: str):
    from huggingface_hub import snapshot_download

    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {tuple(MODELS)}")
    volume.reload()
    path = model_path(model)
    if model_ready(path):
        print(f"{model} already complete at {path}")
        return str(path)
    snapshot_download(
        f"{ORG}/{model}",
        revision=MODELS[model],
        local_dir=path,
        allow_patterns=ALLOW,
    )
    volume.commit()
    return str(path)


@app.function(image=image, **{**edit_gpu_options, "volumes": {str(DATA): volume}})
def answer(run_id: str, model: str, problems: list):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {tuple(MODELS)}")
    start = perf_counter()
    volume.reload()
    path = model_path(model)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id
    encoded = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": edit_prompt(problem)}],
            tokenize=True,
            add_generation_prompt=True,
        )
        for problem in problems
    ]
    order = sorted(range(len(problems)), key=lambda i: (-len(encoded[i]), i))
    net = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda",
    )
    net.eval()
    eos_ids, generate_kwargs, effective = prepare_greedy(net, tokenizer)
    torch.cuda.reset_peak_memory_stats()
    rows = [None] * len(problems)
    payload = dict(
        model=model, revision=MODELS[model], problems=[],
        do_sample=effective.do_sample, repetition_penalty=effective.repetition_penalty,
    )
    with torch.inference_mode():
        for offset in range(0, len(order), BATCH):
            batch_indices = order[offset:offset + BATCH]
            batch_seqs = [encoded[i] for i in batch_indices]
            max_len = max(len(seq) for seq in batch_seqs)
            padded = [[pad_id] * (max_len - len(seq)) + seq for seq in batch_seqs]
            mask = [[0] * (max_len - len(seq)) + [1] * len(seq) for seq in batch_seqs]
            output = net.generate(
                input_ids=torch.tensor(padded, device=net.device),
                attention_mask=torch.tensor(mask, device=net.device),
                **generate_kwargs,
            )
            for idx, seq in zip(batch_indices, output[:, max_len:].tolist()):
                end = next((p for p, token in enumerate(seq) if token in eos_ids), None)
                token_ids = seq if end is None else seq[:end + 1]
                rows[idx] = dict(
                    id=str(problems[idx]["id"]),
                    text=tokenizer.decode(token_ids, skip_special_tokens=True),
                    token_ids=token_ids,
                    n_tokens=len(token_ids),
                    truncated=end is None,
                )
            payload["problems"] = [row for row in rows if row is not None]
            _save(run_id, model, payload)
            done = min(offset + BATCH, len(order))
            peak = torch.cuda.max_memory_allocated()
            print(
                f"{model} {done}/{len(order)} {perf_counter() - start:.1f}s "
                f"peak {peak / 1e9:.1f} GB",
                flush=True,
            )
    payload["problems"] = rows
    payload["seconds"] = perf_counter() - start
    payload["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    _save(run_id, model, payload)
    return payload


@app.local_entrypoint()
def main(folder: str, models: str = ""):
    names = parse_models(models)
    problems = load_lookup_problems(folder)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"edit-models-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")
    jobs = [prepare.spawn(name) for name in names]
    for job in jobs:
        job.get()
    errors = []
    try:
        for name in names:
            try:
                answer.remote(run_id, name, problems)
            except Exception as error:
                print(f"{name} failed: {error}")
                errors.append(error)
    finally:
        _download_results(run_id, local)
    if errors:
        raise ExceptionGroup("Edit model failures", errors)
