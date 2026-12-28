import argparse
import json
from pathlib import Path
from statistics import median

from report import RESULTS
from report_copy_large import _prompt_seconds
from report_lookup import _bootstrap_speedup


OURS = "copy1"
NAMES = ("plain", "copy1", "vllm-plain", "vllm-ngram", "vllm-suffix8", "vllm-suffix32")


def summarize(folder):
    folder = Path(folder)
    data = {name: json.loads((folder / f"{name}.json").read_text())
            for name in NAMES if (folder / f"{name}.json").is_file()}
    if OURS not in data or len(data) < 2:
        raise ValueError(f"{folder} needs {OURS}.json and at least one other racer")
    gpus = {item["gpu_name"] for item in data.values()}
    if len(gpus) != 1:
        raise ValueError(f"Racers ran on different GPUs: {sorted(gpus)}")
    ids = [row["id"] for row in data[OURS]["problems"]]
    answers = {}
    for name, item in data.items():
        if [row["id"] for row in item["problems"]] != ids:
            raise ValueError(f"{name} answered other problems than {OURS}")
        answers[name] = [row["token_ids"] for row in item["problems"]]
    seconds = {name: _prompt_seconds(item["runs"], True) for name, item in data.items()}
    racers = {}
    for name, item in data.items():
        totals = [sum(s["seconds"] + s["prefill_seconds"] for s in run["stats"]) for run in item["runs"]]
        tokens = [sum(s["tokens"] for s in run["stats"]) for run in item["runs"]]
        racer = dict(
            whole_tok_s=sum(t / s for t, s in zip(tokens, totals)) / len(totals),
            total_seconds_runs=totals,
            median_seconds=float(median(seconds[name])),
            tokens=tokens[0],
            identical=item["identical"],
            truncated=sum(row["truncated"] for row in item["problems"]),
            engine=item.get("engine", "ours"),
        )
        base = "vllm-plain" if name.startswith("vllm") else "plain"
        if name != base and base in data:
            racer["speedup_over_own_plain"] = float(seconds[base].sum() / seconds[name].sum())
            racer["differ_from_own_plain"] = sum(a != b for a, b in zip(answers[name], answers[base]))
        if name != OURS:
            # Above 1 means that our copying is faster.
            racer["ours_faster_by"] = float(seconds[name].sum() / seconds[OURS].sum())
            racer["ours_faster_by_ci95"] = _bootstrap_speedup(seconds[name], seconds[OURS])
            racer["edits_where_ours_is_faster"] = int((seconds[OURS] < seconds[name]).sum())
            racer["differ_from_ours"] = sum(a != b for a, b in zip(answers[name], answers[OURS]))
        racers[name] = racer
    return dict(run=folder.name, gpu_name=gpus.pop(), n=len(ids), racers=racers)


def _show(summary):
    print(f"{summary['run']}  {summary['gpu_name']}  {summary['n']} edits")
    for name, row in summary["racers"].items():
        line = (f"  {name:13} {row['whole_tok_s']:.1f} tok/s  median {row['median_seconds']:.2f}s  "
                f"totals {' '.join(f'{s:.1f}' for s in row['total_seconds_runs'])}")
        if "speedup_over_own_plain" in row:
            line += f"  own plain x{row['speedup_over_own_plain']:.2f} differ {row['differ_from_own_plain']}"
        if "ours_faster_by" in row:
            lo, hi = row["ours_faster_by_ci95"]
            line += (f"  ours faster x{row['ours_faster_by']:.2f} [{lo:.2f}, {hi:.2f}] on "
                     f"{row['edits_where_ours_is_faster']}  differ {row['differ_from_ours']}")
        print(line + f"  same twice {row['identical']}  cut {row['truncated']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Race result folder")
    parser.add_argument("--out", default="race_summary.json")
    args = parser.parse_args()
    if Path(args.out).name != args.out:
        parser.exit(1, f"out must be a file name, got {args.out!r}\n")
    try:
        summary = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    (RESULTS / args.out).write_text(json.dumps(summary, indent=2) + "\n")
    _show(summary)


if __name__ == "__main__":
    main()
