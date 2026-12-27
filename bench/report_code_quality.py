import argparse
import json
from pathlib import Path

import numpy as np

from report_quality import mcnemar_exact_pvalue, paired_bootstrap_diff_ci, wilson_ci


RESULTS = Path(__file__).resolve().parent.parent / "results"
DATASETS = ("all", "humaneval", "mbpp")


def _load_rows(folder: Path) -> dict[str, dict[int, dict]]:
    files = sorted(
        path for path in folder.glob("*.json")
        if path.name not in {"exec.json", "code_quality_summary.json"}
    )
    if not files:
        raise ValueError(f"No result files found in {folder}")
    by_precision: dict[str, dict[int, dict]] = {}
    for file in files:
        rows = json.loads(file.read_text())
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Empty or invalid rows in {file}")
        precision = rows[0]["precision"]
        if precision in by_precision:
            raise ValueError(f"Duplicate precision {precision!r} in {folder}")
        indexed = {}
        for row in rows:
            if row["precision"] != precision:
                raise ValueError(f"Mixed precisions in {file}")
            idx = int(row["index"])
            if idx in indexed:
                raise ValueError(f"Duplicate question index {idx} in {file}")
            indexed[idx] = row
        by_precision[precision] = indexed
    return by_precision


def _load_exec(folder: Path) -> dict[tuple[str, int], dict]:
    path = folder / "exec.json"
    if not path.is_file():
        raise ValueError(f"Missing exec.json in {folder}")
    rows = json.loads(path.read_text())
    indexed = {}
    for row in rows:
        key = (row["precision"], int(row["index"]))
        if key in indexed:
            raise ValueError(f"Duplicate exec result {key}")
        indexed[key] = row
    return indexed


def _subset_stats(rows, exec_rows, precision, indices):
    n = len(indices)
    passed = 0
    truncated = 0
    timeouts = 0
    flags = np.zeros(n, dtype=np.int8)
    for pos, idx in enumerate(indices):
        row = rows[idx]
        result = exec_rows.get((precision, idx))
        if result is None:
            raise ValueError(f"Missing exec result for {precision} index {idx}")
        if result["status"] == "passed":
            passed += 1
            flags[pos] = 1
        elif result["status"] == "timeout":
            timeouts += 1
        if row.get("truncated"):
            truncated += 1
    return {
        "n": n,
        "passed": passed,
        "accuracy": passed / n,
        "wilson_ci95": wilson_ci(passed, n),
        "truncated": truncated,
        "timeouts": timeouts,
    }, flags


def _paired(bf16_ok, other_ok, other_precision):
    both_right = int(np.sum((bf16_ok == 1) & (other_ok == 1)))
    only_bf16_right = int(np.sum((bf16_ok == 1) & (other_ok == 0)))
    only_other_right = int(np.sum((bf16_ok == 0) & (other_ok == 1)))
    both_wrong = int(np.sum((bf16_ok == 0) & (other_ok == 0)))
    diff_points = (float(other_ok.mean()) - float(bf16_ok.mean())) * 100.0
    return {
        "baseline": "bf16",
        "candidate": other_precision,
        "both_right": both_right,
        "only_bf16_right": only_bf16_right,
        "only_4bit_right": only_other_right,
        "both_wrong": both_wrong,
        "diff_points": diff_points,
        "diff_ci95_points": paired_bootstrap_diff_ci(bf16_ok, other_ok),
        "mcnemar_exact_p": mcnemar_exact_pvalue(only_bf16_right, only_other_right),
    }


def summarize(folder: Path) -> dict:
    folder = Path(folder)
    by_precision = _load_rows(folder)
    exec_rows = _load_exec(folder)
    if len(by_precision) != 2:
        raise ValueError(f"Expected 2 precisions in {folder}, got {sorted(by_precision)}")
    if "bf16" not in by_precision:
        raise ValueError(f"Expected 'bf16' in {folder}, got {sorted(by_precision)}")
    other_precision = next(p for p in sorted(by_precision) if p != "bf16")
    bf16_rows = by_precision["bf16"]
    other_rows = by_precision[other_precision]
    if set(bf16_rows) != set(other_rows):
        raise ValueError(
            f"Question sets differ between bf16 and {other_precision} "
            f"(only_bf16={sorted(set(bf16_rows) - set(other_rows))[:10]}, "
            f"only_{other_precision}={sorted(set(other_rows) - set(bf16_rows))[:10]})"
        )
    for idx, row in bf16_rows.items():
        if other_rows[idx].get("dataset") != row.get("dataset"):
            raise ValueError(f"Dataset mismatch at index {idx}")
        if other_rows[idx].get("task_id") != row.get("task_id"):
            raise ValueError(f"Task mismatch at index {idx}")

    indices = sorted(bf16_rows)
    splits = {}
    for name in DATASETS:
        if name == "all":
            chosen = indices
        else:
            chosen = [idx for idx in indices if bf16_rows[idx]["dataset"] == name]
        if not chosen:
            continue
        bf16_stats, bf16_ok = _subset_stats(bf16_rows, exec_rows, "bf16", chosen)
        other_stats, other_ok = _subset_stats(other_rows, exec_rows, other_precision, chosen)
        splits[name] = {
            "n_questions": len(chosen),
            "precisions": {"bf16": bf16_stats, other_precision: other_stats},
            "paired": _paired(bf16_ok, other_ok, other_precision),
        }
    return {"run": folder.name, "splits": splits}


def _show(summary: dict) -> None:
    print(f"Run: {summary['run']}")
    for name, split in summary["splits"].items():
        print()
        print(f"{name}: questions={split['n_questions']}")
        print(f"{'Precision':<14} {'Pass':>6} {'Acc':>7} {'95% Wilson CI':>19} {'Trunc':>6} {'Timeout':>8}")
        for precision, stats in split["precisions"].items():
            lo, hi = stats["wilson_ci95"]
            print(
                f"{precision:<14} {stats['passed']:6d} {stats['accuracy'] * 100:6.2f}% "
                f"[{lo * 100:5.2f}%, {hi * 100:5.2f}%] "
                f"{stats['truncated']:6d} {stats['timeouts']:8d}"
            )
        paired = split["paired"]
        lo, hi = paired["diff_ci95_points"]
        print(
            f"Paired ({paired['candidate']} - {paired['baseline']}): "
            f"{paired['diff_points']:+.2f} pts [{lo:+.2f}, {hi:+.2f}] | "
            f"McNemar exact p={paired['mcnemar_exact_p']:.4g}"
        )
        print(
            f"Contingency: both_right={paired['both_right']} only_bf16={paired['only_bf16_right']} "
            f"only_4bit={paired['only_4bit_right']} both_wrong={paired['both_wrong']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Code quality evaluation result folder")
    args = parser.parse_args()
    try:
        summary = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "code_quality_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    _show(summary)


if __name__ == "__main__":
    main()
