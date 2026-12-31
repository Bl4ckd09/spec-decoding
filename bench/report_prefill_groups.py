"""Throughput of the batched decoder for each prefill group setting."""
import argparse
import json
import math
from pathlib import Path

from report import RESULTS
from report_batch import _mean_pair, _tok_s, _validate_pair

KINDS = ("plain", "spec")


def _setting(run):
    return run["prefill_rows"], run["refill_at"]


def _runs(record, kind, setting):
    runs = [run for run in record["runs"] if run["kind"] == kind and _setting(run) == setting]
    if len(runs) != 2:
        raise ValueError(
            f"batch {record['batch']} is missing a {kind} run for {setting[0]}:{setting[1]}")
    return runs


def _check_compare(base, other, comparison):
    differ = sum(left != right for left, right in zip(base, other, strict=True))
    if type(comparison["n_differ"]) is not int or comparison["n_differ"] != differ:
        raise ValueError("Comparison differs from saved outputs")
    gap = comparison["max_logit_gap"]
    if differ:
        if type(gap) not in (int, float) or not math.isfinite(gap) or gap < 0:
            raise ValueError("Invalid logit gap")
    elif gap is not None:
        raise ValueError("Unexpected logit gap for identical outputs")


def summarize_record(record):
    settings = [tuple(item) for item in record["settings"]]
    if not settings:
        raise ValueError("Expected at least one prefill group setting")
    requests = record["requests"]
    rows = []
    for kind in KINDS:
        base = _validate_pair(_runs(record, kind, settings[0]), requests)
        baseline, _ = _mean_pair([_tok_s(run, "total_seconds") for run in _runs(record, kind, settings[0])])
        for setting in settings:
            runs = _runs(record, kind, setting)
            outputs = _validate_pair(runs, requests)
            key = f"{setting[0]}:{setting[1]}"
            compare = record["compare"][kind][key]
            _check_compare(base, outputs, compare)
            reads = [run["stats"]["prefill_groups"] for run in runs]
            if any(type(value) is not int or value <= 0 for value in reads):
                raise ValueError("Invalid prompt reads")
            total = _mean_pair([_tok_s(run, "total_seconds") for run in runs])
            rows.append(dict(
                batch=record["batch"], requests=requests, kind=kind,
                prefill_rows=setting[0], refill_at=setting[1],
                total_tok_s=total,
                ratio=total[0] / baseline,
                prompt_reads=sum(reads) / 2,
                prompts_per_read=requests / (sum(reads) / 2),
                prefill_seconds=sum(run["stats"]["prefill_seconds"] for run in runs) / 2,
                decode_seconds=sum(run["stats"]["decode_seconds"] for run in runs) / 2,
                mean_active_slots=sum(run["stats"]["row_rounds"] / run["stats"]["rounds"]
                                      for run in runs) / 2,
                n_differ=compare["n_differ"], max_logit_gap=compare["max_logit_gap"],
            ))
    return rows


def summarize(folder):
    files = sorted(Path(folder).glob("p*.json"), key=lambda path: int(path.stem[1:]))
    if not files:
        raise ValueError(f"No prefill group result files in {folder}")
    return [row for path in files for row in summarize_record(json.loads(path.read_text()))]


def _show(rows):
    print(f"{'B':>3} {'kind':<5} {'rows':>4} {'refill':>6} {'total tok/s':>28} {'ratio':>7} "
          f"{'reads':>6} {'p/read':>7} {'prefill':>8} {'decode':>8} {'active':>7} "
          f"{'differ':>6} {'max gap':>8}")
    for row in rows:
        mean, (first, second) = row["total_tok_s"]
        speed = f"{mean:.1f} ({first:.1f}, {second:.1f})"
        gap = "-" if row["max_logit_gap"] is None else f"{row['max_logit_gap']:.3f}"
        print(f"{row['batch']:3d} {row['kind']:<5} {row['prefill_rows']:4d} {row['refill_at']:6d} "
              f"{speed:>28} {row['ratio']:6.2f}x {row['prompt_reads']:6.1f} "
              f"{row['prompts_per_read']:7.2f} {row['prefill_seconds']:8.3f} "
              f"{row['decode_seconds']:8.3f} {row['mean_active_slots']:7.2f} "
              f"{row['n_differ']:6d} {gap:>8}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", default="prefill_groups_summary.json")
    args = parser.parse_args()
    try:
        if args.out is not None and (not args.out or "/" in args.out or "\\" in args.out
                                     or Path(args.out).name != args.out):
            raise ValueError(f"out must be a file name, got {args.out!r}")
        rows = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / args.out).write_text(json.dumps(rows, indent=2) + "\n")
    _show(rows)


if __name__ == "__main__":
    main()
