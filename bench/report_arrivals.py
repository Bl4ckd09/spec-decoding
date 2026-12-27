import argparse
import json
from pathlib import Path
from statistics import median

from report import RESULTS

KINDS = ("plain", "spec")
SEEDS = (0, 1)
RUNS = ((0, "plain"), (0, "spec"), (1, "spec"), (1, "plain"))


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
    if got != list(RUNS):
        raise ValueError(f"rate {record['rate']} is missing a run")
    by_seed = {}
    for run in runs:
        by_seed.setdefault(run["seed"], {})[run["kind"]] = run
    for seed in SEEDS:
        plain = [row["arrival_seconds"] for row in by_seed[seed]["plain"]["stats"]["prompts"]]
        spec = [row["arrival_seconds"] for row in by_seed[seed]["spec"]["stats"]["prompts"]]
        if plain != spec or plain != by_seed[seed]["plain"].get("arrivals", plain):
            raise ValueError(f"rate {record['rate']} seed {seed} has different arrivals")
        if spec != by_seed[seed]["spec"].get("arrivals", spec):
            raise ValueError(f"rate {record['rate']} seed {seed} has different arrivals")
    return runs


def summarize_record(record):
    runs = _runs(record)
    summary = dict(rate=record["rate"])
    for kind in KINDS:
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
    print(f"{'rate':>5} {'kind':<5} {'ttft p50':>8} {'ttft p95':>8} {'full p50':>8} "
          f"{'full p95':>8} {'gap p50':>8} {'gap p95':>8} {'wait':>7} {'tok/s':>8} "
          f"{'active':>7} {'prefill':>7} {'s0 full':>8} {'s1 full':>8}")
    for row in rows:
        for kind in KINDS:
            item = row[kind]
            print(f"{row['rate']:5.1f} {kind:<5} {item['first_token'][0]:8.3f} "
                  f"{item['first_token'][1]:8.3f} {item['full_answer'][0]:8.3f} "
                  f"{item['full_answer'][1]:8.3f} {item['max_gap'][0]:8.3f} "
                  f"{item['max_gap'][1]:8.3f} {item['mean_wait']:7.3f} {item['tok_s']:8.2f} "
                  f"{item['mean_active_rows']:7.2f} {item['prefill_share']:7.3f} "
                  f"{item['seed_full_answer'][0]:8.3f} {item['seed_full_answer'][1]:8.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        rows = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "arrivals_summary.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    _show(rows)


if __name__ == "__main__":
    main()
