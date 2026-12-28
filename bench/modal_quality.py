import copy
import gc
import hashlib
import json
from datetime import datetime, timezone
from time import perf_counter
from urllib.request import urlopen
from uuid import uuid4

import modal

from modal_app import (ROOT, TARGET, _download_results, _hf_path, _save,
                       gpu_options, volume)
from modal_dspark import int4_image as dspark_int4_image
from report_quality import extract_answer, extract_gold


app = modal.App("spec-decoding-quality")
DATASET_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
)
DATASET_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
# (batch size, new tokens). Answers cut off in the first pass are generated again in the second.
PASSES = ((32, 512), (16, 1536))
SAVE_EVERY_BATCHES = 5

PRECISIONS = {
    "bf16": (16, False),
    "int4-g32": (4, False),
    "int4-g32-hqq": (4, True),
}

image = dspark_int4_image.add_local_python_source("modal_dspark", "report_quality")
quality_gpu_options = {
    **gpu_options,
    # A10 has twice the memory bandwidth of the L4. This test measures answers, not speed.
    "gpu": "A10",
    "timeout": 4500,
    "retries": 0,
    "max_containers": 2,
}


def _download_dataset() -> list[dict]:
    with urlopen(DATASET_URL, timeout=60) as response:
        raw = response.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATASET_SHA256:
        raise ValueError(
            f"GSM8K dataset sha256 mismatch: expected {DATASET_SHA256}, got {digest}"
        )
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def _format_prompt(question: str) -> list[dict]:
    return [{"role": "user", "content": f"{question}\n{PROMPT_SUFFIX}"}]


def _parse_precisions(precisions: str) -> list[str]:
    items = [p.strip() for p in precisions.split(",") if p.strip()]
    if not items:
        raise ValueError("At least one precision is required")
    seen = set()
    for p in items:
        if p not in PRECISIONS:
            raise ValueError(f"Unsupported precision={p!r}; expected one of {tuple(PRECISIONS)}")
        if p in seen:
            raise ValueError(f"Duplicate precision={p!r}")
        seen.add(p)
    return items


def _prepare_greedy(model, max_new_tokens):
    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.do_sample = False
    gen_cfg.temperature = None
    gen_cfg.top_p = None
    gen_cfg.top_k = None
    if hasattr(gen_cfg, "min_p"):
        gen_cfg.min_p = None
    gen_cfg.repetition_penalty = 1.0
    gen_cfg.num_beams = 1
    model.generation_config = gen_cfg
    kwargs = dict(
        generation_config=gen_cfg,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        use_model_defaults=False,
    )
    prep = dict(kwargs)
    generation_config = prep.pop("generation_config")
    use_model_defaults = prep.pop("use_model_defaults")
    effective, _ = model._prepare_generation_config(
        generation_config, use_model_defaults=use_model_defaults, **prep
    )
    if (
        effective.do_sample is not False
        or effective.num_beams != 1
        or effective.repetition_penalty != 1.0
    ):
        raise RuntimeError(
            "greedy generation config not applied: "
            f"do_sample={effective.do_sample}, num_beams={effective.num_beams}, "
            f"repetition_penalty={effective.repetition_penalty}"
        )
    return kwargs, effective


def _eval_prompts(run_id, precision, prompts, dataset, extra_fields, passes=PASSES):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision={precision!r}; expected one of {tuple(PRECISIONS)}")
    target_bits, hqq = PRECISIONS[precision]

    start = perf_counter()
    total = len(prompts)
    volume.reload()
    model_path = _hf_path(TARGET)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    encoded = [
        tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for prompt in prompts
    ]
    # Longest prompts first, so an out-of-memory error shows in the first batch.
    order = sorted(range(total), key=lambda i: (-len(encoded[i]), i))

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    if target_bits == 4:
        from int4 import quantise_target

        quantise_target(model, group_size=32, hqq=hqq)
        gc.collect()
    model.eval()
    torch.cuda.synchronize()
    print(f"[{precision}] Model ready ({perf_counter() - start:.1f}s)")

    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())

    gen_kwargs, effective = _prepare_greedy(model, passes[0][1])
    print(
        f"[{precision}] do_sample={effective.do_sample} num_beams={effective.num_beams} "
        f"repetition_penalty={effective.repetition_penalty} temperature={effective.temperature} "
        f"top_p={effective.top_p} top_k={effective.top_k}",
        flush=True,
    )

    rows, saved_batches = [], 0
    with torch.inference_mode():
        for pass_num, (batch_size, max_new_tokens) in enumerate(passes, start=1):
            retry = []
            for offset in range(0, len(order), batch_size):
                batch_indices = order[offset:offset + batch_size]
                batch_seqs = [encoded[i] for i in batch_indices]
                max_len = max(len(seq) for seq in batch_seqs)
                padded = [[pad_id] * (max_len - len(seq)) + seq for seq in batch_seqs]
                mask = [[0] * (max_len - len(seq)) + [1] * len(seq) for seq in batch_seqs]
                output = model.generate(
                    input_ids=torch.tensor(padded, device=model.device),
                    attention_mask=torch.tensor(mask, device=model.device),
                    pad_token_id=pad_id,
                    **{**gen_kwargs, "max_new_tokens": max_new_tokens},
                )
                for idx, seq in zip(batch_indices, output[:, max_len:].tolist()):
                    end = next((p for p, token in enumerate(seq) if token in eos_ids), None)
                    if end is None and pass_num < len(passes):
                        retry.append(idx)
                        continue
                    text = tokenizer.decode(seq[:end], skip_special_tokens=True)
                    extra = extra_fields(idx, text)
                    rows.append(dict(
                        index=idx, **extra,
                        generated_tokens=len(seq) if end is None else end + 1,
                        truncated=end is None, generation_pass=pass_num, text=text, precision=precision,
                        do_sample=effective.do_sample,
                    ))
                saved_batches += 1
                if rows and (saved_batches % SAVE_EVERY_BATCHES == 0 or offset + batch_size >= len(order)):
                    _save(run_id, precision, TARGET, dataset, 0, 0.0, sorted(rows, key=lambda row: row["index"]))
                print(f"[{precision}] pass {pass_num}, {min(offset + batch_size, len(order))}/{len(order)}, "
                      f"done {len(rows)}/{total}, right {sum(row['correct'] is True for row in rows)}, "
                      f"retry {len(retry)}, elapsed {perf_counter() - start:.0f}s", flush=True)
            order = retry
    print(f"[{precision}] finished, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


@app.function(image=image, **quality_gpu_options)
def eval_gsm8k(run_id: str, precision: str, limit: int = 0):
    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision={precision!r}; expected one of {tuple(PRECISIONS)}")

    start = perf_counter()
    items = _download_dataset()
    if limit > 0:
        items = items[:limit]
    total = len(items)
    print(f"[{precision}] Loaded {total} GSM8K questions ({perf_counter() - start:.1f}s)")

    golds = [extract_gold(item["answer"]) for item in items]
    prompts = [_format_prompt(item["question"]) for item in items]

    def extra_fields(index, text):
        pred = extract_answer(text)
        return dict(
            gold=str(golds[index]),
            prediction=None if pred is None else str(pred),
            correct=pred == golds[index],
        )

    _eval_prompts(run_id, precision, prompts, "gsm8k", extra_fields)


@app.local_entrypoint()
def main(limit: int = 0, precisions: str = "bf16,int4-g32", wait: bool = True):
    if limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    prec_list = _parse_precisions(precisions)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"quality-{stamp}-{uuid4().hex[:8]}"
    local = ROOT / "results" / run_id
    local.mkdir(parents=True)
    print(f"Results: {local}")

    if not wait:
        # Use with `modal run --detach`. Rows are saved on the volume, `fetch` downloads them.
        for precision in prec_list:
            print(f"{precision}: {eval_gsm8k.spawn(run_id, precision, limit).object_id}")
        return

    errors = []
    try:
        outcomes = list(
            eval_gsm8k.starmap(
                [(run_id, p, limit) for p in prec_list],
                return_exceptions=True,
            )
        )
        errors.extend(item for item in outcomes if isinstance(item, Exception))
    finally:
        _download_results(run_id, local)
    if errors:
        raise ExceptionGroup("Quality evaluation failures", errors)


@app.local_entrypoint()
def fetch(run_id: str):
    local = ROOT / "results" / run_id
    local.mkdir(parents=True, exist_ok=True)
    _download_results(run_id, local)
