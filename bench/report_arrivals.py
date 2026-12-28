import argparse
import json
from pathlib import Path
from statistics import median

from report import RESULTS

KINDS = ("plain", "spec")
SEEDS = (0, 1)
RUNS = ((0, "plain"), (0, "spec"), (1, "spec"), (1, "plain"))
SIZE_KINDS = ("plain", "plain-small", "spec", "spec-small")
SIZE_RUNS = ((0, "plain"), (0, "plain-small"), (0, "spec"), (0, "spec-small"),
             (1, "spec-small"), (1, "spec"), (1, "plain-small"), (1, "plain"))


def _kinds(record):
    return SIZE_KINDS if record.get("sizes") else KINDS


def _percentile(values, p):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    k = (len(ordered) - 1) * p / 100
    lo = int(k)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (k - lo)


def _pair(values):
    return median(values), _percentile(values, 95)


def _runs(record):
    runs = record["runs"]
    got = [(run["seed"], run["kind"]) for run in runs]
    if got != list(SIZE_RUNS if record.get("sizes") else RUNS):
        raise ValueError(f"rate {record['rate']} is missing a run")
    by_seed = {}
    for run in runs:
        by_seed.setdefault(run["seed"], {})[run["kind"]] = run
    for seed in SEEDS:
        plain = [row["arrival_seconds"] for row in by_seed[seed]["plain"]["stats"]["prompts"]]
        for run in by_seed[seed].values():
            times = [row["arrival_seconds"] for row in run["stats"]["prompts"]]
            if times != plain or times != run.get("arrivals", times):
                raise ValueError(f"rate {record['rate']} seed {seed} has different arrivals")
    return runs


def _compare_sizes(runs, kind):
    """The same requests with a fixed batch and with small batches."""
    before, after, differ = [], [], 0
    by_run = {(run["seed"], run["kind"]): run for run in runs}
    for seed in SEEDS:
        fixed, small = by_run[seed, kind], by_run[seed, f"{kind}-small"]
        for times, run in ((before, fixed), (after, small)):
            times.extend(row["finish_seconds"] - row["arrival_seconds"]
                         for row in run["stats"]["prompts"])
        differ += sum(a != b for a, b in zip(fixed["outputs"], small["outputs"]))
    return dict(median_speedup=median(before) / median(after), requests=len(before),
                faster=sum(b > a for b, a in zip(before, after)), outputs_differ=differ)


def summarize_record(record):
    runs = _runs(record)
    summary = dict(rate=record["rate"])
    for kind in _kinds(record):
        kind_runs = [run for run in runs if run["kind"] == kind]
        first, full, gaps, waits = [], [], [], []
        tok_s, active, prefill_share = [], [], []
        seed_full = {}
        for run in kind_runs:
            stats = run["stats"]
            prompts = stats["prompts"]
            run_full = []
            for row in prompts:
                first.append(row["first_token_seconds"] - row["arrival_seconds"])
                answered = row["finish_seconds"] - row["arrival_seconds"]
                full.append(answered)
                run_full.append(answered)
                gaps.append(row["max_gap_seconds"])
                waits.append(row["start_seconds"] - row["arrival_seconds"])
            tokens = sum(row["tokens"] for row in prompts)
            if stats["total_seconds"] <= 0 or stats["rounds"] <= 0:
                raise ValueError("invalid totals")
            tok_s.append(tokens / stats["total_seconds"])
            active.append(stats["row_rounds"] / stats["rounds"])
            prefill_share.append(stats["prefill_seconds"] / stats["total_seconds"])
            seed_full[run["seed"]] = median(run_full)
        summary[kind] = dict(
            first_token=_pair(first),
            full_answer=_pair(full),
            max_gap=_pair(gaps),
            mean_wait=sum(waits) / len(waits),
            tok_s=sum(tok_s) / len(tok_s),
            mean_active_rows=sum(active) / len(active),
            prefill_share=sum(prefill_share) / len(prefill_share),
            seed_full_answer=seed_full,
        )
        if kind.endswith("-small"):
            summary[kind]["mean_batch"] = sum(
                run["stats"]["slot_rounds"] / run["stats"]["rounds"] for run in kind_runs
            ) / len(kind_runs)
            summary[kind]["against_fixed"] = _compare_sizes(runs, kind.removesuffix("-small"))
    return summary


def _records(folder):
    folder = Path(folder)
    files = sorted(folder.glob("r*.json"), key=lambda path: float(path.stem[1:]))
    if not files:
        raise ValueError(f"No arrivals result files in {folder}")
    return [json.loads(path.read_text()) for path in files]


def summarize(folder):
    return [summarize_record(record) for record in _records(folder)]


def _show(rows):
    print(f"{'rate':>5} {'kind':<11} {'ttft p50':>8} {'ttft p95':>8} {'full p50':>8} "
          f"{'full p95':>8} {'gap p50':>8} {'gap p95':>8} {'wait':>7} {'tok/s':>8} "
          f"{'active':>7} {'prefill':>7} {'s0 full':>8} {'s1 full':>8}")
    for row in rows:
        for kind in SIZE_KINDS:
            if kind not in row:
                continue
            item = row[kind]
            print(f"{row['rate']:5.1f} {kind:<11} {item['first_token'][0]:8.3f} "
                  f"{item['first_token'][1]:8.3f} {item['full_answer'][0]:8.3f} "
                  f"{item['full_answer'][1]:8.3f} {item['max_gap'][0]:8.3f} "
                  f"{item['max_gap'][1]:8.3f} {item['mean_wait']:7.3f} {item['tok_s']:8.2f} "
                  f"{item['mean_active_rows']:7.2f} {item['prefill_share']:7.3f} "
                  f"{item['seed_full_answer'][0]:8.3f} {item['seed_full_answer'][1]:8.3f}")
            if "against_fixed" in item:
                fixed = item["against_fixed"]
                print(f"      mean batch {item['mean_batch']:.2f}, median {fixed['median_speedup']:.2f}x "
                      f"sooner than the fixed batch, sooner on {fixed['faster']} of "
                      f"{fixed['requests']}, outputs differ {fixed['outputs_differ']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", default="arrivals_summary.json")
    args = parser.parse_args()
    try:
        rows = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    if Path(args.out).name != args.out:
        parser.exit(1, f"out must be a file name, got {args.out!r}\n")
    out = RESULTS / args.out
    out.write_text(json.dumps(rows, indent=2) + "\n")
    _show(rows)


if __name__ == "__main__":
    main()
