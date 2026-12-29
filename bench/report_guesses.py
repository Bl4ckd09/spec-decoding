"""Throughput of the batched decoder for each number of guesses."""
import argparse
import json
from pathlib import Path

from report import RESULTS
from report_batch import _mean_pair, _tok_s, _tokens


def summarize_record(record, price=4.29):
    groups = {}
    for run in record["runs"]:
        groups.setdefault(run["k"], []).append(run)
    rows = []
    for k, runs in groups.items():
        if len(runs) != 2:
            raise ValueError(f"batch {record['batch']} is missing a run for k={k}")
        total = _mean_pair([_tok_s(run, "total_seconds") for run in runs])
        # Prefill makes the first token of every output.
        per_round = [(_tokens(run) - len(run["outputs"])) / run["stats"]["row_rounds"] for run in runs]
        compare = {} if k is None else record["compare"][str(k)]
        rows.append(dict(
            batch=record["batch"], requests=record["requests"], kind=runs[0]["kind"], k=k,
            total_tok_s=total,
            speedup=total[0] / rows[0]["total_tok_s"][0] if rows else 1.0,
            tokens_per_round_per_row=sum(per_round) / 2,
            n_differ=compare.get("n_differ"), max_logit_gap=compare.get("max_logit_gap"),
            dollars_per_million_tokens=price * 1_000_000 / (total[0] * 3600),
        ))
    return rows


def summarize(folder, price=4.29):
    files = sorted(Path(folder).glob("g*.json"), key=lambda path: int(path.stem[1:]))
    if not files:
        raise ValueError(f"No guesses result files in {folder}")
    return [row for path in files for row in summarize_record(json.loads(path.read_text()), price)]


def _show(rows):
    print(f"{'B':>3} {'k':>5} {'total tok/s':>28} {'speedup':>8} {'tok/rnd':>8} "
          f"{'differ':>6} {'max gap':>8} {'$/Mtok':>8}")
    for row in rows:
        mean, (first, second) = row["total_tok_s"]
        speed = f"{mean:.1f} ({first:.1f}, {second:.1f})"
        differ = "-" if row["n_differ"] is None else row["n_differ"]
        gap = "-" if row["max_logit_gap"] is None else f"{row['max_logit_gap']:.3f}"
        print(f"{row['batch']:3d} {row['k'] or 'plain':>5} {speed:>28} {row['speedup']:7.2f}x "
              f"{row['tokens_per_round_per_row']:8.3f} {differ:>6} {gap:>8} "
              f"{row['dollars_per_million_tokens']:8.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--price", type=float, default=4.29)
    parser.add_argument("--out", default="guesses_summary.json")
    args = parser.parse_args()
    try:
        rows = summarize(args.folder, args.price)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / args.out).write_text(json.dumps(rows, indent=2) + "\n")
    _show(rows)


if __name__ == "__main__":
    main()
