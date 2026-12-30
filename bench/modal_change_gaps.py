"""Measure on one L4 how close to a tie the model was where answers changed between two runs."""
import json
from collections import Counter
from pathlib import Path

import modal

from modal_app import DATA, ROOT, volume
from modal_batch import (ALLOWED_GPUS, _first_diff, batch_bf16, batch_cpu, batch_gpu_options,
                         prepare_batch)
from modal_dflash import MAX_LEN
from probe_batch import load_target

app = modal.App("spec-decoding-change-gaps")
PROMPTS = 48
NEAR = 0.5

# Every module this file imports goes into both images.
cpu = batch_cpu.add_local_python_source("modal_batch", "specdec", "dflash", "dspark")
image = batch_bf16.add_local_python_source("modal_batch")


def _load(folders):
    """Outputs of the first run of each (gpu, batch, requests, kind, k)."""
    found = {}
    for folder in folders:
        paths = sorted(Path(folder).glob("*.json"))
        if not paths:
            raise ValueError(f"No result files in {folder}")
        for path in paths:
            record = json.loads(path.read_text())
            name = record["gpu_name"]
            gpu = next((gpu for gpu in ALLOWED_GPUS if gpu in name), name)
            here = {}
            for run in record["runs"]:
                key = (gpu, record["batch"], record["requests"], run["kind"], run.get("k"))
                here.setdefault(key, run["outputs"])
            for key, outputs in here.items():
                if key in found:
                    raise ValueError(f"{key} found twice, again in {path}")
                found[key] = outputs
    return found


def collect_pairs(old_folders, new_folders):
    old, new = _load(old_folders), _load(new_folders)
    found = {}
    for key, outputs in new.items():
        if key not in old:
            raise ValueError(f"{key} has no old run")
        if len(old[key]) != len(outputs):
            raise ValueError(f"{key} has {len(old[key])} old and {len(outputs)} new outputs")
        pairs = Counter((i % PROMPTS, tuple(a), tuple(b))
                        for i, (a, b) in enumerate(zip(old[key], outputs)) if a != b)
        found[key] = dict(requests=len(outputs), changed=pairs.total(), pairs=pairs)
    return found


def unique_pairs(found):
    return sorted({pair for row in found.values() for pair in row["pairs"]})


def first_difference(a, b):
    """Position of the first change and both tokens there. None marks the end of a prefix."""
    pos = _first_diff(a, b)
    if pos is None:
        return None
    return pos, *(side[pos] if pos < len(side) else None for side in (a, b))


def measure_pair(logits, pos, old, new):
    logits = logits.float()
    top = logits.topk(2).values
    below = [None if token is None else float(top[0] - logits[token]) for token in (old, new)]
    return dict(position=pos, old_token=old, new_token=new, gap=float(top[0] - top[1]),
                old_below_top=below[0], new_below_top=below[1])


def summarise(found, measured, yardstick):
    """`measured` maps pairs to rows. `yardstick` holds one list of gaps per prompt."""
    settings = []
    for (gpu, batch, _, kind, k), row in found.items():
        values = [(r["old_below_top"], r["new_below_top"])
                  for r in (measured[pair] for pair in row["pairs"] if pair in measured)]
        # At least one of the two tokens exists.
        worst = [max(v for v in pair if v is not None) for pair in values]
        settings.append(dict(
            gpu=gpu, batch=batch, kind=kind, k=k,
            requests=row["requests"], changed=row["changed"], unique=len(row["pairs"]),
            measured=len(values), missing_tokens=sum(pair.count(None) for pair in values),
            largest_below_top=max(worst, default=None),
            over_0_5=sum(v > NEAR for v in worst),
        ))
    gaps = [gap for prompt in yardstick for gap in prompt]
    return dict(settings=settings, yardstick_positions=len(gaps),
                yardstick_share=sum(gap <= NEAR for gap in gaps) / len(gaps))


@app.function(image=cpu, volumes={str(DATA): volume}, timeout=3600, memory=32768)
def prepare():
    return prepare_batch.local()


@app.function(image=image, **{**batch_gpu_options, "timeout": 7200, "volumes": {str(DATA): volume}})
def measure(prompts: list, pairs: list, answers: list):
    import torch
    from dflash import DFlashTarget
    from dspark import VERIFY_BLOCK_SIZE

    volume.reload()
    model, layer_ids, _ = load_target("bf16")
    tokens = [list(ids) for _, _, ids in prompts]
    rows, yardstick = [], []
    with torch.inference_mode():
        single = DFlashTarget(model, layer_ids, MAX_LEN, compile=False, block_size=VERIFY_BLOCK_SIZE)
        for i, a, b in pairs:
            pos, old, new = first_difference(a, b)
            ids = torch.tensor(tokens[i] + list(a[:pos]), device=model.device)
            single.crop(0)
            logits, _ = single.prefill_with_features(ids)
            rows.append(measure_pair(logits, pos, old, new))
        for prompt, answer in zip(tokens, answers):
            ids = torch.tensor([prompt + list(answer)], device=model.device)
            # The logits at the last prompt token predict the first answer token.
            logits = model(input_ids=ids, use_cache=False).logits[0, len(prompt) - 1:-1]
            top = logits.float().topk(2).values
            yardstick.append((top[:, 0] - top[:, 1]).tolist())
    return rows, yardstick


@app.local_entrypoint()
def main(old: str, new: str):
    old, new = ([ROOT / part.strip() for part in text.split(",") if part.strip()]
                for text in (old, new))
    found = collect_pairs(old, new)
    answers = next((outputs[:PROMPTS] for (gpu, batch, _, kind, _), outputs in _load(new).items()
                    if (gpu, batch, kind) == ("L4", 1, "plain")), None)
    if answers is None:
        raise ValueError("The yardstick needs a new L4 batch 1 plain run")
    pairs = unique_pairs(found)
    rows, yardstick = measure.remote(prepare.remote(), pairs, answers)
    summary = summarise(found, dict(zip(pairs, rows)), yardstick)
    record = dict(summary=summary, yardstick=yardstick, pairs=[
        dict(prompt=i, **row, old=a, new=b) for (i, a, b), row in zip(pairs, rows)])
    (ROOT / "results" / "change_gaps_summary.json").write_text(json.dumps(record) + "\n")
    for row in summary["settings"]:
        print(" ".join(f"{name}={value}" for name, value in row.items()))
    print(f"yardstick: {summary['yardstick_share']:.3f} of {summary['yardstick_positions']} "
          f"positions have gap <= {NEAR}")
