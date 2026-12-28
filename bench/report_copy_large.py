import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from report import RESULTS
from report_lookup import _bootstrap_speedup


VARIANTS = ("plain", "copy4", "copy1")
COPY = ("copy4", "copy1")


def _load(folder, name):
    path = Path(folder) / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}")
    data = json.loads(path.read_text())
    if not data.get("runs"):
        raise ValueError(f"No runs in {path}")
    return data


def _tokens(run):
    return sum(stats["tokens"] for stats in run["stats"])


def _seconds(run, whole):
    total = 0.0
    for stats in run["stats"]:
        total += stats["seconds"]
        if whole:
            total += stats["prefill_seconds"]
    return total


def _variant_summary(data):
    runs = data["runs"]
    decode = [_tokens(run) / _seconds(run, False) for run in runs]
    whole = [_tokens(run) / _seconds(run, True) for run in runs]
    tokens = sum(_tokens(run) for run in runs) / len(runs)
    rounds = sum(sum(stats["rounds"] for stats in run["stats"]) for run in runs) / len(runs)
    copy_rounds = sum(sum(stats.get("copy_rounds", 0) for stats in run["stats"]) for run in runs) / len(runs)
    whole_s = []
    n = len(runs[0]["stats"])
    for i in range(n):
        whole_s.append(sum(run["stats"][i]["seconds"] + run["stats"][i]["prefill_seconds"]
                           for run in runs) / len(runs))
    return dict(
        decode_tok_s=sum(decode) / len(decode),
        decode_tok_s_runs=decode,
        whole_tok_s=sum(whole) / len(whole),
        whole_tok_s_runs=whole,
        tokens_per_round=(tokens / rounds) if rounds else None,
        copy_round_share=(copy_rounds / rounds) if rounds else 0.0,
        median_whole_seconds=float(median(whole_s)),
        identical=data.get("identical"),
    )


def _prompt_seconds(runs, whole):
    n = len(runs[0]["stats"])
    out = []
    for i in range(n):
        values = []
        for run in runs:
            stats = run["stats"][i]
            values.append(stats["seconds"] + (stats["prefill_seconds"] if whole else 0.0))
        out.append(sum(values) / len(values))
    return np.array(out, dtype=np.float64)


def _against_plain(plain, other, plain_sum, other_sum, compare):
    per_prompt = [float(p / o) if o else None for p, o in zip(plain, other)]
    finite = [value for value in per_prompt if value is not None]
    compare = compare or {}
    return dict(
        decode_speedup=float(plain.sum() / other.sum()) if other.sum() else None,
        decode_speedup_ci95=_bootstrap_speedup(plain, other) if other.sum() else None,
        decode_speedup_median=float(median(finite)) if finite else None,
        decode_speedup_min=float(min(finite)) if finite else None,
        decode_speedup_max=float(max(finite)) if finite else None,
        prompts_slower=int(sum(o > p for p, o in zip(plain, other))),
        n_differ=compare.get("n_differ"),
        max_gap=compare.get("max_gap"),
        decode_tok_s_speedup=(
            other_sum["decode_tok_s"] / plain_sum["decode_tok_s"]
            if plain_sum["decode_tok_s"] else None
        ),
        whole_tok_s_speedup=(
            other_sum["whole_tok_s"] / plain_sum["whole_tok_s"]
            if plain_sum["whole_tok_s"] else None
        ),
    )


def summarize(folder):
    folder = Path(folder)
    data = {name: _load(folder, name) for name in VARIANTS}
    variants = {name: _variant_summary(data[name]) for name in VARIANTS}
    plain_decode = _prompt_seconds(data["plain"]["runs"], False)
    plain_whole = _prompt_seconds(data["plain"]["runs"], True)
    against = {}
    for name in COPY:
        decode = _against_plain(
            plain_decode, _prompt_seconds(data[name]["runs"], False),
            variants["plain"], variants[name], data[name].get("compare"),
        )
        whole_plain = plain_whole
        whole_other = _prompt_seconds(data[name]["runs"], True)
        whole_ratios = [float(p / o) if o else None for p, o in zip(whole_plain, whole_other)]
        finite = [value for value in whole_ratios if value is not None]
        decode.update(
            whole_speedup=float(whole_plain.sum() / whole_other.sum()) if whole_other.sum() else None,
            whole_speedup_ci95=_bootstrap_speedup(whole_plain, whole_other) if whole_other.sum() else None,
            whole_speedup_median=float(median(finite)) if finite else None,
            whole_speedup_min=float(min(finite)) if finite else None,
            whole_speedup_max=float(max(finite)) if finite else None,
            whole_prompts_slower=int(sum(o > p for p, o in zip(whole_plain, whole_other))),
        )
        against[name] = decode
    return dict(
        run=folder.name,
        model=data["plain"].get("model"),
        gpu_name=data["plain"].get("gpu_name"),
        variants=variants,
        against_plain=against,
    )


def _show(summary):
    print(summary["gpu_name"])
    for name in VARIANTS:
        row = summary["variants"][name]
        decode_runs = " ".join(f"{value:.2f}" for value in row["decode_tok_s_runs"])
        whole_runs = " ".join(f"{value:.2f}" for value in row["whole_tok_s_runs"])
        tpr = row["tokens_per_round"]
        print(
            f"  {name:6} decode {row['decode_tok_s']:.2f} tok/s ({decode_runs})  "
            f"whole {row['whole_tok_s']:.2f} tok/s ({whole_runs})  "
            f"tok/round {tpr:.2f}  copy {row['copy_round_share']:.1%}  "
            f"median whole {row['median_whole_seconds']:.3f}s"
        )
    for name in COPY:
        row = summary["against_plain"][name]
        lo, hi = row["decode_speedup_ci95"]
        wlo, whi = row["whole_speedup_ci95"]
        print(
            f"  {name}/plain decode {row['decode_speedup']:.2f}x [{lo:.2f}x, {hi:.2f}x]  "
            f"median {row['decode_speedup_median']:.2f}x  "
            f"range [{row['decode_speedup_min']:.2f}x, {row['decode_speedup_max']:.2f}x]  "
            f"slower {row['prompts_slower']}  "
            f"tok/s {row['decode_tok_s_speedup']:.2f}x"
        )
        print(
            f"  {name}/plain whole {row['whole_speedup']:.2f}x [{wlo:.2f}x, {whi:.2f}x]  "
            f"median {row['whole_speedup_median']:.2f}x  "
            f"range [{row['whole_speedup_min']:.2f}x, {row['whole_speedup_max']:.2f}x]  "
            f"slower {row['whole_prompts_slower']}  "
            f"tok/s {row['whole_tok_s_speedup']:.2f}x  "
            f"differ {row['n_differ']}  gap {row['max_gap']}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Copy-large result folder")
    parser.add_argument("--out")
    args = parser.parse_args()
    try:
        summary = summarize(args.folder)
        name = "copy_large_summary.json" if args.out is None else args.out
        if not name or "/" in name or "\\" in name or Path(name).name != name:
            raise ValueError(f"out must be a file name, got {name!r}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / name
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    _show(summary)


if __name__ == "__main__":
    main()
