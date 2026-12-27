import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


RESULTS = Path(__file__).resolve().parent.parent / "results"
PRECISIONS = ("bf16", "int4-g32")
STYLES = ("normal", "code-only")
DATASETS = ("all", "humaneval", "mbpp")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def _seconds(row):
    return row["prefill_seconds"] + row["decode_seconds"]


def _index(row):
    return int(row["prompt"])


def _load_cell(folder, precision, style):
    path = folder / precision
    files = sorted(path.glob(f"*answers-{style}-*.json")) if path.is_dir() else []
    if len(files) != 1:
        raise ValueError(f"Expected one {precision}/{style} result file in {folder}")
    rows = json.loads(files[0].read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Empty or invalid rows in {files[0]}")
    indexed = {}
    for row in rows:
        if row.get("precision") != precision or row.get("style") != style:
            raise ValueError(f"Mismatched precision or style in {files[0]}")
        idx = _index(row)
        if idx in indexed:
            raise ValueError(f"Duplicate task {idx} in {files[0]}")
        indexed[idx] = row
    return indexed


def _load_exec(folder):
    path = folder / "exec.json"
    if not path.is_file():
        raise ValueError(f"Missing exec.json in {folder}")
    indexed = {}
    for row in json.loads(path.read_text()):
        key = (row["precision"], row["style"], int(row["index"]))
        if key in indexed:
            raise ValueError(f"Duplicate exec result {key}")
        indexed[key] = row
    return indexed


def _cell_stats(rows, exec_rows, precision, style, indices):
    seconds = []
    tokens = 0
    decode = 0.0
    passed = 0
    truncated = 0
    for idx in indices:
        row = rows[idx]
        result = exec_rows.get((precision, style, idx))
        if result is None:
            raise ValueError(f"Missing exec result for {precision} {style} index {idx}")
        seconds.append(_seconds(row))
        tokens += row["tokens"]
        decode += row["decode_seconds"]
        if result["status"] == "passed":
            passed += 1
        if row.get("truncated"):
            truncated += 1
    if decode <= 0:
        raise ValueError(f"Invalid decode seconds for {precision} {style}")
    return {
        "n": len(indices),
        "mean_seconds": float(mean(seconds)),
        "median_seconds": float(median(seconds)),
        "mean_tokens": tokens / len(indices),
        "tokens_per_second": tokens / decode,
        "passed": passed,
        "truncated": truncated,
    }


def _ratio_ci(numer, denom, *, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    numer = np.asarray(numer, dtype=np.float64)
    denom = np.asarray(denom, dtype=np.float64)
    point = float(numer.sum() / denom.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(numer), size=(n_resamples, len(numer)))
    ratios = numer[idx].sum(axis=1) / denom[idx].sum(axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return point, [float(lo), float(hi)]


def _paired_ratio(left, right, indices, *, n_resamples, seed):
    numer = [_seconds(left[idx]) for idx in indices]
    denom = [_seconds(right[idx]) for idx in indices]
    ratio, ci95 = _ratio_ci(numer, denom, n_resamples=n_resamples, seed=seed)
    sooner = sum(n < d for n, d in zip(numer, denom))
    return {"ratio": ratio, "ci95": ci95, "n": len(indices), "n_left_sooner": sooner}


def summarize(folder, *, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    folder = Path(folder)
    cells = {
        (precision, style): _load_cell(folder, precision, style)
        for precision in PRECISIONS
        for style in STYLES
    }
    exec_rows = _load_exec(folder)
    reference = None
    for key, rows in cells.items():
        ids = {(idx, rows[idx]["dataset"]) for idx in rows}
        if reference is None:
            reference = ids
        elif ids != reference:
            raise ValueError(f"Task sets differ for {key[0]} {key[1]}")

    indices = sorted(idx for idx, _dataset in reference)
    by_dataset = {
        name: [idx for idx in indices if name == "all" or cells[("bf16", "normal")][idx]["dataset"] == name]
        for name in DATASETS
    }

    stats = {}
    for precision in PRECISIONS:
        stats[precision] = {}
        for style in STYLES:
            stats[precision][style] = _cell_stats(
                cells[(precision, style)], exec_rows, precision, style, indices
            )

    int4_over_bf16 = {}
    for style in STYLES:
        int4_over_bf16[style] = {}
        for name, chosen in by_dataset.items():
            if not chosen:
                continue
            paired = _paired_ratio(
                cells[("int4-g32", style)], cells[("bf16", style)], chosen,
                n_resamples=n_resamples, seed=seed,
            )
            int4_over_bf16[style][name] = {
                "ratio": paired["ratio"],
                "ci95": paired["ci95"],
                "n": paired["n"],
                "n_int4_sooner": paired["n_left_sooner"],
            }

    code_only_over_normal = {}
    for precision in PRECISIONS:
        paired = _paired_ratio(
            cells[(precision, "code-only")], cells[(precision, "normal")], indices,
            n_resamples=n_resamples, seed=seed,
        )
        code_only_over_normal[precision] = {
            "ratio": paired["ratio"],
            "ci95": paired["ci95"],
            "n": paired["n"],
        }

    return {
        "run": folder.name,
        "bootstrap_resamples": n_resamples,
        "bootstrap_seed": seed,
        "cells": stats,
        "paired": {
            "int4_over_bf16": int4_over_bf16,
            "code_only_over_normal": code_only_over_normal,
        },
    }


def _show(summary):
    print(f"Run: {summary['run']}")
    print(
        f"{'Precision':<10} {'Style':<10} {'Mean s':>8} {'Med s':>8} "
        f"{'Tokens':>8} {'Tok/s':>8} {'Pass':>6} {'Trunc':>6}"
    )
    for precision in PRECISIONS:
        for style in STYLES:
            cell = summary["cells"][precision][style]
            print(
                f"{precision:<10} {style:<10} {cell['mean_seconds']:8.3f} "
                f"{cell['median_seconds']:8.3f} {cell['mean_tokens']:8.1f} "
                f"{cell['tokens_per_second']:8.2f} {cell['passed']:6d} {cell['truncated']:6d}"
            )
    print()
    print("4-bit / bf16 total seconds")
    for style, splits in summary["paired"]["int4_over_bf16"].items():
        for name, paired in splits.items():
            lo, hi = paired["ci95"]
            print(
                f"  {style:<10} {name:<10} {paired['ratio']:.3f} "
                f"[{lo:.3f}, {hi:.3f}]  4-bit sooner {paired['n_int4_sooner']}/{paired['n']}"
            )
    print("code-only / normal total seconds")
    for precision, paired in summary["paired"]["code_only_over_normal"].items():
        lo, hi = paired["ci95"]
        print(f"  {precision:<10} {paired['ratio']:.3f} [{lo:.3f}, {hi:.3f}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Answer-time result folder")
    args = parser.parse_args()
    try:
        summary = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "answer_time_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    _show(summary)


if __name__ == "__main__":
    main()
