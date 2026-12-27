import argparse
import json
from pathlib import Path

from report import RESULTS

KINDS = ("plain", "spec")


def _runs(record, kind):
    runs = [run for run in record["runs"] if run["kind"] == kind]
    if len(runs) != 2:
        raise ValueError(f"batch {record['batch']} is missing a {kind} run")
    return runs


def _tokens(run):
    return sum(len(output) for output in run["outputs"])


def _tok_s(run, key):
    seconds = run["stats"][key]
    if seconds <= 0:
        raise ValueError(f"invalid {key}")
    return _tokens(run) / seconds


def _mean_pair(values):
    return sum(values) / len(values), values


def summarize_record(record):
    summary = dict(batch=record["batch"], n_differ=record["n_differ"],
                   max_logit_gap=record["max_logit_gap"],
                   spec_runs_equal=record["spec_runs_equal"],
                   peak_memory_bytes=record["peak_memory_bytes"])
    for kind in KINDS:
        runs = _runs(record, kind)
        total = [_tok_s(run, "total_seconds") for run in runs]
        decode = [_tok_s(run, "decode_seconds") for run in runs]
        tokens_per = []
        active = []
        finish = []
        for run in runs:
            stats = run["stats"]
            row_rounds = stats["row_rounds"]
            tokens_per.append(_tokens(run) / row_rounds if row_rounds else 0.0)
            active.append(row_rounds / stats["rounds"] if stats["rounds"] else 0.0)
            finish.append(sum(row["finish_seconds"] for row in stats["prompts"]) / len(stats["prompts"]))
        summary[kind] = dict(
            total_tok_s=_mean_pair(total),
            decode_tok_s=_mean_pair(decode),
            tokens_per_round_per_row=sum(tokens_per) / 2,
            mean_active_rows=sum(active) / 2,
            mean_finish_seconds=sum(finish) / 2,
        )
    summary["ratio_total"] = summary["spec"]["total_tok_s"][0] / summary["plain"]["total_tok_s"][0]
    summary["ratio_decode"] = summary["spec"]["decode_tok_s"][0] / summary["plain"]["decode_tok_s"][0]
    return summary


def summarize(folder):
    folder = Path(folder)
    files = sorted(folder.glob("b*.json"), key=lambda path: int(path.stem[1:]))
    if not files:
        raise ValueError(f"No batch result files in {folder}")
    return [summarize_record(json.loads(path.read_text())) for path in files]


def _show(rows):
    print(f"{'B':>3} {'kind':<5} {'total tok/s':>22} {'decode tok/s':>22} "
          f"{'tok/rnd':>8} {'active':>7} {'finish':>8}")
    for row in rows:
        for kind in KINDS:
            item = row[kind]
            total_mean, total = item["total_tok_s"]
            decode_mean, decode = item["decode_tok_s"]
            print(f"{row['batch']:3d} {kind:<5} {total_mean:8.2f} ({total[0]:.2f}, {total[1]:.2f}) "
                  f"{decode_mean:8.2f} ({decode[0]:.2f}, {decode[1]:.2f}) "
                  f"{item['tokens_per_round_per_row']:8.3f} {item['mean_active_rows']:7.2f} "
                  f"{item['mean_finish_seconds']:8.3f}")
        print(f"{row['batch']:3d} ratio total={row['ratio_total']:.3f} decode={row['ratio_decode']:.3f} "
              f"differ={row['n_differ']} max_gap={row['max_logit_gap']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        rows = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "batch_summary.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    _show(rows)


if __name__ == "__main__":
    main()
