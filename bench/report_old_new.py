"""Compare old and new decoder commits from one old-new run."""
import argparse
import json
from pathlib import Path

from report import RESULTS
from report_batch import _tok_s, _validate_pair
from report_guesses import summarize_record

CHILDREN = ((1, "old"), (2, "new"), (3, "new"), (4, "old"))


def _record(folder, index, version):
    child = Path(folder) / f"{index}-{version}"
    files = sorted(child.glob("g*.json"), key=lambda path: int(path.stem[1:])) if child.is_dir() else []
    if not files:
        raise ValueError(f"Missing child {index}-{version}")
    return json.loads(files[0].read_text())


def _outputs(record, k):
    return next(run["outputs"] for run in record["runs"] if run["k"] == k)


def _step(record, name, k):
    value = record["step_ms"][name]
    if name == "plain":
        return value
    return value[str(k)] if str(k) in value else value[k]


def _span(values):
    return dict(mean=sum(values) / len(values), min=min(values), max=max(values))


def summarize(folder):
    folder = Path(folder)
    records = [_record(folder, index, version) for index, version in CHILDREN]
    names = {record["gpu_name"] for record in records}
    if len(names) != 1:
        raise ValueError(f"GPU name differs between children: {sorted(names)}")
    gpu_name = next(iter(names))
    grouped = {"old": [], "new": []}
    for (index, version), record in zip(CHILDREN, records, strict=True):
        summarize_record(record)
        grouped[version].append(record)
    ks = [None, *sorted({run["k"] for run in records[0]["runs"] if run["k"] is not None})]
    rows = []
    for k in ks:
        item = dict(k=k, gpu_name=gpu_name)
        for version, items in grouped.items():
            speeds = [_tok_s(run, "total_seconds") for record in items
                      for run in record["runs"] if run["k"] == k]
            item[version] = _span(speeds)
            item[f"{version}_plain_ms"] = sum(_step(record, "plain", k) for record in items) / len(items)
            if k is not None:
                item[f"{version}_check_ms"] = sum(_step(record, "check", k) for record in items) / len(items)
                item[f"{version}_draft_ms"] = sum(_step(record, "draft", k) for record in items) / len(items)
        item["ratio"] = item["new"]["mean"] / item["old"]["mean"]
        old, new = _outputs(grouped["old"][0], k), _outputs(grouped["new"][0], k)
        item["n_differ"] = sum(left != right for left, right in zip(old, new, strict=True))
        for record in records:
            _validate_pair([run for run in record["runs"] if run["k"] == k], record["requests"])
        rows.append(item)
    return rows


def _show(rows):
    print(f"{'k':>5} {'old tok/s':>28} {'new tok/s':>28} {'new/old':>8} "
          f"{'old ms':>22} {'new ms':>22} {'differ':>6}")
    for row in rows:
        def speed(side):
            item = row[side]
            return f"{item['mean']:.1f} ({item['min']:.1f}, {item['max']:.1f})"

        def steps(side):
            if row["k"] is None:
                return f"{row[f'{side}_plain_ms']:.2f}"
            return (f"{row[f'{side}_plain_ms']:.2f}/"
                    f"{row[f'{side}_check_ms']:.2f}/{row[f'{side}_draft_ms']:.2f}")

        print(f"{row['k'] or 'plain':>5} {speed('old'):>28} {speed('new'):>28} {row['ratio']:7.2f}x "
              f"{steps('old'):>22} {steps('new'):>22} {row['n_differ']:6d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", default="old_new_summary.json")
    args = parser.parse_args()
    try:
        rows = summarize(args.folder)
        if not args.out or "/" in args.out or "\\" in args.out or Path(args.out).name != args.out:
            raise ValueError(f"out must be a file name, got {args.out!r}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / args.out).write_text(json.dumps(rows, indent=2) + "\n")
    _show(rows)


if __name__ == "__main__":
    main()
