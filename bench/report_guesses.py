"""Throughput of the batched decoder for each number of guesses."""
import argparse
import json
import math
from pathlib import Path

from report import RESULTS
from report_batch import _mean_pair, _tok_s, _tokens, _validate_comparison, _validate_pair


def summarize_record(record, price=None):
    if price is None:
        gpu = record.get("gpu_name")
        if gpu not in ("H100", "NVIDIA H100", "NVIDIA H100 80GB HBM3"):
            raise ValueError(f"Specify --price in dollars per GPU hour for gpu_name={gpu!r}")
        price = 4.29
    if not math.isfinite(price) or price <= 0:
        raise ValueError("Invalid hourly price")
    groups = {}
    for run in record["runs"]:
        k = run["k"]
        if k is not None and (type(k) is not int or not 1 <= k <= 7):
            raise ValueError("Invalid guess count")
        if run["kind"] != ("plain" if k is None else "spec"):
            raise ValueError("Run kind and guess count disagree")
        groups.setdefault(k, []).append(run)
    if None not in groups or len(groups) < 2:
        raise ValueError("Expected a plain baseline and speculative runs")
    ks = sorted(k for k in groups if k is not None)
    expected = set(map(str, ks))
    if set(record["compare"]) != expected:
        raise ValueError("Comparison coverage differs from measured guesses")
    if "step_ms" in record:
        for phase in ("check", "draft"):
            if set(record["step_ms"][phase]) != expected:
                raise ValueError("Step timing coverage differs from measured guesses")
    plain = _validate_pair(groups[None], record["requests"])
    baseline, _ = _mean_pair([_tok_s(run, "total_seconds") for run in groups[None]])
    rows = []
    for k in [None, *ks]:
        runs = groups[k]
        if k is not None:
            spec = _validate_pair(runs, record["requests"])
            _validate_comparison(plain, spec, record["compare"][str(k)])
        total = _mean_pair([_tok_s(run, "total_seconds") for run in runs])
        # Prefill makes the first token of every output.
        per_round = [(_tokens(run) - len(run["outputs"])) / run["stats"]["row_rounds"] for run in runs]
        compare = {} if k is None else record["compare"][str(k)]
        rows.append(dict(
            batch=record["batch"], requests=record["requests"], kind=runs[0]["kind"], k=k,
            total_tok_s=total,
            speedup=total[0] / baseline,
            tokens_per_round_per_row=sum(per_round) / 2,
            n_differ=compare.get("n_differ"), max_logit_gap=compare.get("max_logit_gap"),
            dollars_per_million_tokens=price * 1_000_000 / (total[0] * 3600),
        ))
    return rows


def summarize(folder, price=None):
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
    parser.add_argument("--price", type=float,
                        help="Dollars per GPU hour. Only recognized H100 records default to 4.29.")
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
