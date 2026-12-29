"""Find where the time of one target step goes. One process per PyTorch version."""
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter


def _spread(mask, scores):
    # HF masks are boolean (True = visible) or additive floats, shaped (batch, 1, n, window).
    mask = mask[:, :, None]
    if mask.dtype.is_floating_point:
        return scores + mask
    return scores.masked_fill(~mask, float("-inf"))


def grouped_attention(query, key, value, mask, scaling):
    """Grouped-query attention without copying keys and values for each query head."""
    batch, heads, n, dim = query.shape
    groups, window = key.shape[1], key.shape[2]
    rows = heads // groups * n
    scores = query.reshape(batch, groups, rows, dim) @ key.transpose(-1, -2) * scaling
    scores = _spread(mask, scores.view(batch, groups, heads // groups, n, window))
    weights = scores.float().softmax(-1).to(value.dtype).view(batch, groups, rows, window)
    return (weights @ value).view(batch, heads, n, dim)


def flex(query, key, value, mask, scaling):
    from torch.nn.attention.flex_attention import flex_attention

    def visible(score, b, h, q, k):
        return score.masked_fill(~mask[0, 0, q, k], float("-inf"))

    return flex_attention(query, key, value, score_mod=visible, scale=scaling, enable_gqa=True)


def make_attention(kind, window, stock):
    """An attention function in the shape transformers calls, over the first `window` slots."""
    def attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
        key, value = key[:, :, :window], value[:, :, :window]
        mask = attention_mask[..., :window]
        if kind == "sdpa":
            return stock(module, query, key, value, mask, scaling=scaling, **kwargs)
        out = dict(grouped=grouped_attention, flex=flex)[kind](query, key, value, mask, scaling)
        return out.transpose(1, 2).contiguous(), None
    return attention


VARIANTS = (("sdpa", 2048), ("sdpa", 1024), ("grouped", 2048), ("grouped", 1024), ("flex", 1024))


def profile_step(torch, step, steps=5):
    """GPU time by kernel, and how long the GPU was busy, per step."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
    kernels, spans = {}, []
    for event in prof.events():
        if str(event.device_type).endswith("CUDA"):
            start, end = event.time_range.start, event.time_range.end
            row = kernels.setdefault(event.name, [0, 0.0])
            row[0] += 1
            row[1] += end - start
            spans.append((start, end))
    busy, last = 0.0, float("-inf")
    for start, end in sorted(spans):
        busy += max(0.0, end - max(start, last))
        last = max(last, end)
    top = sorted(kernels.items(), key=lambda item: -item[1][1])[:25]
    return dict(busy_ms=busy / steps / 1000,
                kernels=[dict(name=name[:120], count=count / steps, ms=us / steps / 1000)
                         for name, (count, us) in top])


def main(job_path, out_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from specdec import StaticHFModel

    job = json.loads(Path(job_path).read_text())
    path, block, fill = job["model_path"], job["block"], job["fill"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = tokenizer(Path(job["text"]).read_text())["input_ids"][:fill + block]
    if len(ids) < fill + block:
        raise ValueError(f"The text has {len(ids)} tokens, need {fill + block}")
    ids = torch.tensor(ids, device="cuda")
    net = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                               attn_implementation="sdpa", device_map="cuda").eval()
    weights = sum(p.numel() * p.element_size() for p in net.parameters())
    record = dict(torch=torch.__version__, gpu_name=torch.cuda.get_device_name(), fill=fill,
                  block=block, weight_bytes=weights, variants=[])
    stock = ALL_ATTENTION_FUNCTIONS["sdpa"]
    expected = None

    def save():
        Path(out_path).write_text(json.dumps(record) + "\n")

    for kind, window in VARIANTS:
        began = perf_counter()
        row = dict(kind=kind, window=window)
        record["variants"].append(row)
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        ALL_ATTENTION_FUNCTIONS["sdpa"] = stock
        try:
            with torch.inference_mode():
                target = StaticHFModel(net, 2048, (1, block))
                target.prefill(ids[:fill])
                ALL_ATTENTION_FUNCTIONS["sdpa"] = make_attention(kind, window, stock)
                for n in (1, block):
                    def step():
                        target.crop(fill)
                        logits = target.forward(ids[fill:fill + n])
                        return logits, logits.argmax(-1).tolist()

                    for _ in range(4):
                        logits, greedy = step()
                    times = []
                    for _ in range(40):
                        start = perf_counter()
                        step()
                        times.append(1000 * (perf_counter() - start))
                    row[f"ms_{n}"] = median(times)
                    row[f"range_{n}"] = [min(times), max(times)]
                    print(f"{torch.__version__} {kind} {window} n={n} {median(times):.2f} ms", flush=True)
                    if n == block:
                        logits = logits.float()
                        if expected is None:
                            expected = logits.clone()
                        row["same_tokens"] = int((logits.argmax(-1) == expected.argmax(-1)).sum())
                        row["largest_logit_change"] = (logits - expected).abs().max().item()
                    if (kind, window) in (("sdpa", 2048), ("grouped", 1024)):
                        save()
                        row[f"profile_{n}"] = profile_step(torch, step)
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"[:600]
            print(f"{kind} {window} failed: {row['error']}", flush=True)
        row["seconds"] = perf_counter() - began
        target = None
        save()


if __name__ == "__main__":
    # Without these the profiler can crash on replayed CUDA graphs.
    os.environ.setdefault("DISABLE_CUPTI_LAZY_REINIT", "1")
    os.environ.setdefault("TEARDOWN_CUPTI", "0")
    main(*sys.argv[1:])
