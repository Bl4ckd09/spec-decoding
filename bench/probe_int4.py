import gc
import json
import traceback
from datetime import datetime, timezone
from time import perf_counter

import modal

from modal_app import (DATA, HF_PINS, PROMPTS, ROOT, TARGET, _encode, _hf_path,
                       _prompts, base, gpu_options, volume)

app = modal.App("spec-decoding-int4-probe")
image = (
    base.pip_install("torch==2.7.1", "accelerate==1.8.1", *HF_PINS, "torchao==0.12.0")
    .add_local_python_source("modal_app", "modal_fast", "specdec", "dflash", "int4")
    .add_local_file(ROOT / "bench" / "prompts.json", PROMPTS)
)
DSPARK_CONFIG = (DATA / "hf" / "dspark_qwen3_8b_block7"
                 / "03326e5043815da1f81b109078b2889737c26017" / "config.json")
VARIANTS = (("bf16", None, False), ("int4-g32", 32, False), ("int4-g32-hqq", 32, True), ("int4-g128", 128, False))
MAX_LEN, BLOCK_SIZE, WARMUP, REPEATS, GEN_TOKENS = 512, 8, 3, 60, 64


def _select_variants(variants=None):
    if not variants:
        return VARIANTS
    by_name = {entry[0]: entry for entry in VARIANTS}
    names = [name.strip() for name in variants.split(",") if name.strip()]
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"Unknown variants: {', '.join(unknown)}")
    return (by_name["bf16"], *(by_name[name] for name in dict.fromkeys(names) if name != "bf16"))


def _summary(samples):
    s = sorted(samples)
    def pct(p):
        k = (len(s) - 1) * p / 100
        lo = int(k)
        return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (k - lo)
    return {"median_ms": pct(50), "p10_ms": pct(10), "p90_ms": pct(90)}


@app.function(image=image, **{**gpu_options, "timeout": 2400})
def probe(variants: str = ""):
    import torch
    from transformers import AutoModelForCausalLM

    from dflash import DFlashTarget
    from int4 import quantise_target
    from modal_fast import _graph_guards
    from specdec import generate_plain

    selected = _select_variants(variants)
    volume.reload()
    prompts = _encode(_prompts(8))
    layer_ids = json.loads(DSPARK_CONFIG.read_text())["target_layer_ids"]
    sync, refs, rows = torch.cuda.synchronize, [], []

    def run_variant(name, group_size, hqq):
        with torch.no_grad():
            before_mem = torch.cuda.memory_allocated()
            t0 = perf_counter()
            model = AutoModelForCausalLM.from_pretrained(
                _hf_path(TARGET), local_files_only=True, dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map="cuda",
            )
            sync()
            load_s = perf_counter() - t0

            quantised, quant_s = 0, 0.0
            if group_size is not None:
                t1 = perf_counter()
                quantised = quantise_target(model, group_size=group_size, hqq=hqq)
                sync()
                quant_s = perf_counter() - t1
                print(f"{name}: quantised {quantised} layers", flush=True)
                gc.collect()
            weight_bytes = torch.cuda.memory_allocated() - before_mem

            target = DFlashTarget(model, layer_ids, MAX_LEN, compile=True, block_size=BLOCK_SIZE)
            probe_ids = torch.tensor(prompts[0][2], device=model.device)
            prefix, block = probe_ids[:-BLOCK_SIZE], probe_ids[-BLOCK_SIZE:]
            require_replay, check_graphs = _graph_guards(model.device)

            sync()
            t2 = perf_counter()
            target.crop(0)
            target.prefill_with_features(prefix)
            for label, call in ((f"{name} forward(1)", lambda: target.forward(block[:1])),
                                (f"{name} verify(8)", lambda: target.verify(block))):
                for _ in range(WARMUP):
                    target.crop(len(prefix))
                    call()
                require_replay(label)
            sync()
            warmup_s = perf_counter() - t2

            def time_op(call):
                ms = []
                for _ in range(REPEATS):
                    target.crop(len(prefix))
                    sync()
                    t = perf_counter()
                    call()
                    sync()
                    ms.append(1000 * (perf_counter() - t))
                    check_graphs()
                return _summary(ms)

            torch.cuda.reset_peak_memory_stats()
            target.crop(0)
            target.prefill_with_features(prefix)
            forward_1 = time_op(lambda: target.forward(block[:1]))
            verify_8 = time_op(lambda: target.verify(block))
            peak_bytes = torch.cuda.max_memory_allocated()

            if group_size is None:
                eos = model.generation_config.eos_token_id
                eos = {eos} if isinstance(eos, int) else set(eos or ())
                gen = torch.Generator(device=model.device)
                for _, _, ids in prompts:
                    target.crop(0)
                    refs.append(generate_plain(target, ids, GEN_TOKENS, 0.0, gen, eos)[0])

            matched = total = 0
            for (_, _, ids), ref in zip(prompts, refs):
                seq = torch.tensor(ids + ref, device=model.device, dtype=torch.long)
                logits = model(input_ids=seq[None], use_cache=False).logits[0]
                preds = logits[len(ids) - 1:len(ids) - 1 + len(ref)].argmax(dim=-1).tolist()
                matched += sum(a == b for a, b in zip(preds, ref))
                total += len(ref)

            return dict(
                variant=name, group_size=group_size, quantised_layers=quantised,
                forward_1=forward_1, verify_8=verify_8,
                agreement_pct=100.0 * matched / total,
                agreement_matched=matched, agreement_total=total,
                weight_memory_bytes=weight_bytes, peak_memory_bytes=peak_bytes,
                load_seconds=load_s, quantise_seconds=quant_s, warmup_seconds=warmup_s,
            )

    for name, group_size, hqq in selected:
        try:
            row = run_variant(name, group_size, hqq)
        except Exception as exc:
            if group_size is None:
                raise
            row = dict(variant=name, error=str(exc), traceback=traceback.format_exc())
        finally:
            gc.collect()
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


@app.local_entrypoint()
def main(variants: str = ""):
    _select_variants(variants)
    rows = probe.remote(variants)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / f"int4-probe-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nSaved: {out}")
    print(f"{'variant':12s} {'fwd(ms)':>10s} {'ver(ms)':>10s} {'agree%':>8s} {'wt(GB)':>8s} {'pk(GB)':>8s} {'warm(s)':>8s}")
    for r in rows:
        if "error" in r:
            print(f"{r['variant']:12s} ERROR: {r['error']}")
            continue
        print(f"{r['variant']:12s} {r['forward_1']['median_ms']:10.2f} "
              f"{r['verify_8']['median_ms']:10.2f} {r['agreement_pct']:8.2f} "
              f"{r['weight_memory_bytes'] / 1e9:8.2f} {r['peak_memory_bytes'] / 1e9:8.2f} "
              f"{r['warmup_seconds']:8.1f}")
