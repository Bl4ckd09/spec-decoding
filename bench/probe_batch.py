import gc
import json
import os
import traceback
from datetime import datetime, timezone
from time import perf_counter

import modal

from modal_app import DATA, ROOT, TARGET, _hf_path, gpu_options, volume
from modal_dflash import CACHE, MAX_LEN, REPEATS, WARMUP, _check_prompts, _measure, _warm
from modal_dspark import DRAFT_PATH, compile_cache, int4_compile_cache
from modal_fast import _graph_guards
from modal_repeat import PRECISIONS, bf16_image, cpu, int4_image, prepare_repeat

app = modal.App("spec-decoding-batch-probe")
ALLOWED_PRECISIONS = ("bf16", "int4-g32")
ALLOWED_BATCHES = (1, 2, 4, 8)
VERIFY = 8
TOKENS_PER_ROUND = {"bf16": 3.652, "int4-g32": 3.561}
ROUND_MS = {"bf16": 84.59, "int4-g32": 46.88}

probe_cpu = cpu.add_local_python_source("modal_repeat", "modal_fast")
probe_bf16 = bf16_image.add_local_python_source("modal_repeat", "batch", "grouped")
probe_int4 = int4_image.add_local_python_source("modal_repeat", "batch", "grouped")
probe_gpu_options = {
    **gpu_options,
    "timeout": 3600,
    "retries": 0,
    "single_use_containers": True,
}


def _parse_batches(batches):
    values = [int(part) for part in str(batches).split(",") if part.strip()]
    if not values or any(value not in ALLOWED_BATCHES for value in values):
        raise ValueError(f"batches must be a subset of {ALLOWED_BATCHES}, got {batches!r}")
    return values


def _validate(precision, batches):
    if precision not in ALLOWED_PRECISIONS:
        raise ValueError(f"Unsupported precision={precision!r}; expected one of {ALLOWED_PRECISIONS}")
    return _parse_batches(batches)


def _cycle(prompts):
    groups = {}
    for prompt in prompts:
        groups.setdefault(prompt[1], []).append(prompt)
    kinds = list(groups)
    cycled = []
    for i in range(max(len(group) for group in groups.values())):
        for kind in kinds:
            if i < len(groups[kind]):
                cycled.append(groups[kind][i])
    return cycled


def _summary(samples):
    ordered = sorted(samples)

    def pct(p):
        k = (len(ordered) - 1) * p / 100
        lo = int(k)
        return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (k - lo)

    return {"median_ms": pct(50), "p10_ms": pct(10), "p90_ms": pct(90)}


def _oom(exc):
    text = str(exc).lower()
    return "out of memory" in text or exc.__class__.__name__ == "OutOfMemoryError"


def load_target(precision):
    import torch
    from transformers import AutoModelForCausalLM

    target_bits, hqq = PRECISIONS[precision]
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
    layer_ids = json.loads((DRAFT_PATH / "config.json").read_text())["target_layer_ids"]
    return model, layer_ids, sync


def project(rows, tokens_per_round, round_overhead_ms):
    projected = []
    for row in rows:
        if "plain_ms" not in row:
            continue
        batch = row["batch"]
        plain = 1000 * batch / row["plain_ms"]
        spec = (1000 * batch * tokens_per_round
                / (row["draft_ms"] + row["verify_ms"] + round_overhead_ms))
        projected.append(dict(batch=batch, plain_tok_s=plain, spec_tok_s=spec, ratio=spec / plain))
    return projected


@app.function(image=probe_cpu, volumes=gpu_options["volumes"], timeout=3600, memory=32768)
def prepare_batch():
    return prepare_repeat.local()


def _run_probe(prompts, precision, batches, cache_vol, run_id):
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"

    import torch

    from batch import BatchDraft, BatchTarget
    from dflash import DFlashTarget
    from dspark import VERIFY_BLOCK_SIZE, DSparkDraft

    _check_prompts(prompts, False, 128, VERIFY_BLOCK_SIZE, expected=48)
    volume.reload()
    cache_vol.reload()
    model, layer_ids, sync = load_target(precision)
    cycled = _cycle(prompts)
    rows = []
    folder = DATA / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)

    def save():
        (folder / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
        volume.commit()

    with torch.no_grad():
        single_target = DFlashTarget(model, layer_ids, MAX_LEN, compile=False,
                                     block_size=VERIFY_BLOCK_SIZE)
        single_draft = DSparkDraft.from_pretrained(DRAFT_PATH, model, MAX_LEN, compile=False).eval()
        require_replay, check_graphs = _graph_guards(model.device)

        for batch in batches:
            batch_target = batch_draft = None
            try:
                torch.cuda.reset_peak_memory_stats()
                batch_target = BatchTarget(model, layer_ids, batch, MAX_LEN, compile=True)
                batch_draft = BatchDraft(single_draft, batch, compile=True)
                chosen = cycled[:batch]
                prefixes, blocks, seeds, features, lengths = [], [], [], [], []
                for row, (_, _, ids) in enumerate(chosen):
                    tokens = torch.tensor(ids, device=model.device)
                    prefix, block = tokens[:-VERIFY], tokens[-VERIFY:]
                    single_target.crop(0)
                    _, prefix_features = single_target.prefill_with_features(prefix)
                    batch_target.load_row(row, single_target.cache, single_target.length)
                    logits, feat = single_target.verify(block)
                    single_draft.prefill(prefix_features)
                    batch_draft.load_row(row)
                    prefixes.append(prefix)
                    blocks.append(block)
                    seeds.append(logits[-1].argmax())
                    features.append(feat)
                    lengths.append(single_draft.length)
                lengths_t = torch.tensor(lengths, device=model.device)
                verify_ids = torch.stack(blocks)
                verify_pos = lengths_t[:, None] + torch.arange(VERIFY, device=model.device)
                plain_ids = verify_ids[:, :1]
                plain_pos = lengths_t[:, None]
                draft_seeds = torch.stack(seeds)
                draft_features = torch.stack(features)

                def run_plain():
                    return batch_target.step(plain_ids, plain_pos)

                def run_verify():
                    return batch_target.step(verify_ids, verify_pos)

                draft_counts = torch.full_like(lengths_t, VERIFY)

                def run_draft():
                    return batch_draft.propose(draft_seeds, draft_features, lengths_t, draft_counts)

                for name, call in (("plain", run_plain), ("verify", run_verify), ("draft", run_draft)):
                    _warm(f"B={batch} {name}", call, require_replay)

                def time_op(call):
                    samples = [_measure(sync, check_graphs, call) for _ in range(REPEATS)]
                    return _summary(samples)

                plain = time_op(run_plain)
                verify = time_op(run_verify)
                draft = time_op(run_draft)
                peak = torch.cuda.max_memory_allocated()

                batch_logits, _ = run_verify()
                batch_tokens, batch_draft_logits = run_draft()
                verify_equal = draft_equal = 0
                verify_diff = draft_diff = 0.0
                for row, (prefix, block, seed, feat) in enumerate(
                    zip(prefixes, blocks, seeds, features)
                ):
                    single_target.crop(0)
                    prefix_features = single_target.prefill_with_features(prefix)[1]
                    ref_logits, _ = single_target.verify(block)
                    single_draft.prefill(prefix_features)
                    ref_tokens, ref_draft_logits = single_draft.propose(seed.reshape(1), feat)
                    verify_equal += int((batch_logits[row].argmax(-1) == ref_logits.argmax(-1)).sum())
                    draft_equal += int((batch_tokens[row] == ref_tokens).sum())
                    verify_diff = max(verify_diff, (batch_logits[row] - ref_logits).abs().max().item())
                    draft_diff = max(draft_diff, (batch_draft_logits[row] - ref_draft_logits).abs().max().item())
                record = dict(
                    batch=batch, precision=precision, plain=plain, verify=verify, draft=draft,
                    plain_ms=plain["median_ms"], verify_ms=verify["median_ms"],
                    draft_ms=draft["median_ms"],
                    verify_argmax_equal=verify_equal / (batch * VERIFY),
                    draft_argmax_equal=draft_equal / (batch * (VERIFY - 1)),
                    verify_logit_max_abs=verify_diff, draft_logit_max_abs=draft_diff,
                    peak_memory_bytes=peak,
                )
            except Exception as exc:
                if not _oom(exc):
                    raise
                record = dict(batch=batch, precision=precision, error=str(exc),
                              traceback=traceback.format_exc())
            finally:
                del batch_target, batch_draft
                gc.collect()
                torch._dynamo.reset()
                torch.cuda.empty_cache()
                require_replay, check_graphs = _graph_guards(model.device)
            print(json.dumps(record), flush=True)
            rows.append(record)
            save()
            if "error" in record:
                break
    cache_vol.commit()
    return rows


@app.function(image=probe_bf16, **{**probe_gpu_options, "volumes": {str(DATA): volume, CACHE: compile_cache}})
def probe_bf16_fn(prompts: list, precision: str, batches: str, run_id: str):
    return _run_probe(prompts, precision, _parse_batches(batches), compile_cache, run_id)


@app.function(image=probe_int4, **{**probe_gpu_options, "volumes": {str(DATA): volume, CACHE: int4_compile_cache}})
def probe_int4_fn(prompts: list, precision: str, batches: str, run_id: str):
    return _run_probe(prompts, precision, _parse_batches(batches), int4_compile_cache, run_id)


def _print_table(precision, rows):
    print(f"{'B':>3s} {'plain':>10s} {'verify':>10s} {'draft':>10s} {'v_eq':>7s} {'d_eq':>7s} {'peakGB':>8s}")
    timed = [row for row in rows if "plain_ms" in row]
    for row in rows:
        if "error" in row:
            print(f"{row['batch']:3d} ERROR: {row['error']}")
            continue
        print(f"{row['batch']:3d} {row['plain_ms']:10.2f} {row['verify_ms']:10.2f} {row['draft_ms']:10.2f} "
              f"{row['verify_argmax_equal']:7.3f} {row['draft_argmax_equal']:7.3f} "
              f"{row['peak_memory_bytes'] / 1e9:8.2f}")
    base = next((row for row in timed if row["batch"] == 1), None)
    if base is None:
        return
    overhead = max(0.0, ROUND_MS[precision] - base["draft_ms"] - base["verify_ms"])
    print(f"overhead_ms={overhead:.2f} tokens_per_round={TOKENS_PER_ROUND[precision]}")
    print(f"{'B':>3s} {'plain_tok/s':>12s} {'spec_tok/s':>12s} {'ratio':>8s}")
    for item in project(timed, TOKENS_PER_ROUND[precision], overhead):
        print(f"{item['batch']:3d} {item['plain_tok_s']:12.2f} {item['spec_tok_s']:12.2f} {item['ratio']:8.3f}")


@app.local_entrypoint()
def main(precision: str = "bf16", batches: str = "1,2,4,8"):
    _validate(precision, batches)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"batch-probe-{precision}-{stamp}"
    prompts = prepare_batch.remote()
    fn = probe_bf16_fn if precision == "bf16" else probe_int4_fn
    rows = fn.remote(prompts, precision, batches, run_id)
    out = ROOT / "results" / f"batch-probe-{precision}-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Saved: {out}")
    _print_table(precision, rows)
