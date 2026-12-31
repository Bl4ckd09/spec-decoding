import argparse
import json
import math
from pathlib import Path

from report import RESULTS

KINDS = ("plain", "spec")


def _runs(record, kind):
    runs = [run for run in record["runs"] if run["kind"] == kind]
    if len(runs) != 2:
        raise ValueError(f"batch {record['batch']} is missing a {kind} run")
    return runs


def _validate_pair(runs, requests):
    if len(runs) != 2 or type(requests) is not int or requests <= 0:
        raise ValueError("Expected two runs and a positive request count")
    for run in runs:
        outputs, stats = run["outputs"], run["stats"]
        prompts = stats.get("prompts")
        if not isinstance(outputs, list) or len(outputs) != requests or not isinstance(prompts, list) or len(prompts) != requests:
            raise ValueError("Request count differs from outputs or prompt statistics")
        for tokens, prompt in zip(outputs, prompts):
            if (not isinstance(tokens, list) or not tokens or type(prompt["tokens"]) is not int
                    or len(tokens) != prompt["tokens"] or any(type(t) is not int or t < 0 for t in tokens)):
                raise ValueError("Invalid token IDs or output length")
        if type(stats["row_rounds"]) is not int or stats["row_rounds"] <= 0:
            raise ValueError("Invalid row rounds")
    if runs[0]["outputs"] != runs[1]["outputs"]:
        raise ValueError("Greedy outputs changed across repeats")
    return runs[0]["outputs"]


def _validate_comparison(plain, spec, comparison):
    changed = [(a, b) for a, b in zip(plain, spec, strict=True) if a != b]
    differences = len(changed)
    if (type(comparison["n_differ"]) is not int or comparison["n_differ"] != differences
            or comparison.get("spec_runs_equal") is not True):
        raise ValueError("Comparison differs from saved outputs")
    gap = comparison["max_logit_gap"]
    if differences:
        if type(gap) not in (int, float) or not math.isfinite(gap) or gap < 0:
            raise ValueError("Invalid logit gap")
    elif gap is not None:
        raise ValueError("Unexpected logit gap for identical outputs")


    # Older guess sweeps only stored aggregate comparisons.
    if "differences" in comparison:
        gaps = []
        for (a, b), row in zip(changed, comparison["differences"], strict=True):
            pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            if (row["position"] != pos or row["plain"] != (a[pos] if pos < len(a) else None)
                    or row["spec"] != (b[pos] if pos < len(b) else None)):
                raise ValueError("First difference disagrees with saved outputs")
            value = row["gap"]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid difference gap")
            gaps.append(value)
        if max(gaps, default=None) != gap:
            raise ValueError("Maximum logit gap disagrees with differences")


def _tokens(run):
    return sum(len(output) for output in run["outputs"])


def _tok_s(run, key):
    seconds = run["stats"][key]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"invalid {key}")
    return _tokens(run) / seconds


def _mean_pair(values):
    return sum(values) / len(values), values


def summarize_record(record, price=None):
    summary = dict(batch=record["batch"], n_differ=record["n_differ"],
                   max_logit_gap=record["max_logit_gap"],
                   spec_runs_equal=record["spec_runs_equal"],
                   peak_memory_bytes=record["peak_memory_bytes"],
                   requests=record.get("requests", record["n_prompts"]))
    if record["n_prompts"] != summary["requests"]:
        raise ValueError("Prompt and request counts disagree")
    if any(run["kind"] not in KINDS for run in record["runs"]):
        raise ValueError("Unknown run kind")
    plain, spec = (_validate_pair(_runs(record, kind), summary["requests"]) for kind in KINDS)
    _validate_comparison(plain, spec, record)
    step_ms = record.get("step_ms")
    for kind in KINDS:
        runs = _runs(record, kind)
        total = [_tok_s(run, "total_seconds") for run in runs]
        decode = [_tok_s(run, "decode_seconds") for run in runs]
        tokens_per = []
        active = []
        finish = []
        ms_per_round = []
        prefill = []
        prefill_share = []
        for run in runs:
            stats = run["stats"]
            row_rounds = stats["row_rounds"]
            rounds = stats["rounds"]
            if rounds <= 0:
                raise ValueError("invalid rounds")
            tokens_per.append(_tokens(run) / row_rounds if row_rounds else 0.0)
            active.append(row_rounds / rounds)
            finish.append(sum(row["finish_seconds"] for row in stats["prompts"]) / len(stats["prompts"]))
            ms_per_round.append(1000 * stats["decode_seconds"] / rounds)
            prefill.append(stats["prefill_seconds"])
            if stats["total_seconds"] <= 0:
                raise ValueError("invalid total_seconds")
            prefill_share.append(stats["prefill_seconds"] / stats["total_seconds"])
        item = dict(
            total_tok_s=_mean_pair(total),
            decode_tok_s=_mean_pair(decode),
            tokens_per_round_per_row=sum(tokens_per) / 2,
            mean_active_rows=sum(active) / 2,
            mean_finish_seconds=sum(finish) / 2,
            decode_ms_per_round=sum(ms_per_round) / 2,
            prefill=sum(prefill) / 2,
            prefill_share=sum(prefill_share) / 2,
        )
        if step_ms is not None:
            used = step_ms["plain"] if kind == "plain" else step_ms["check"] + step_ms["draft"]
            item["overhead_ms_per_round"] = item["decode_ms_per_round"] - used
        if price is not None:
            item["dollars_per_million_tokens"] = price * 1_000_000 / (item["total_tok_s"][0] * 3600)
        summary[kind] = item
    if record.get("short_width"):
        summary["short_width"] = record["short_width"]
        summary["cache_capacity"] = record["cache_capacity"]
    summary["ratio_total"] = summary["spec"]["total_tok_s"][0] / summary["plain"]["total_tok_s"][0]
    summary["ratio_decode"] = summary["spec"]["decode_tok_s"][0] / summary["plain"]["decode_tok_s"][0]
    return summary


def _precision(record):
    return record.get("precision", "bf16")


def _gpu(record):
    return record.get("gpu", "L4")


def _folder_precision(records):
    values = {_precision(record) for record in records}
    if len(values) != 1:
        raise ValueError(f"mixed precisions: {sorted(values)}")
    return values.pop()


def _folder_gpu(records):
    values = {_gpu(record) for record in records}
    if len(values) != 1:
        raise ValueError(f"mixed GPUs: {sorted(values)}")
    return values.pop()


def _summary_name(precision, out=None, gpu="L4"):
    if out is not None:
        if not out or "/" in out or "\\" in out or Path(out).name != out:
            raise ValueError(f"out must be a file name, got {out!r}")
        return out
    if gpu == "L4":
        if precision == "bf16":
            return "batch_summary.json"
        return f"batch_{precision}_summary.json"
    return f"batch_{precision}_{gpu}_summary.json"


def _records(folder):
    folder = Path(folder)
    files = sorted(folder.glob("b*.json"), key=lambda path: int(path.stem[1:]))
    if not files:
        raise ValueError(f"No batch result files in {folder}")
    return [json.loads(path.read_text()) for path in files]


def _mode(run):
    return run.get("prefill", "single")


def _mode_records(record):
    modes = []
    for run in record["runs"]:
        mode = _mode(run)
        if mode not in modes:
            modes.append(mode)
    split = []
    for mode in modes:
        sub = dict(record)
        sub["runs"] = [run for run in record["runs"] if _mode(run) == mode]
        compare = record.get("prefill_compare", {}).get(mode)
        if compare is not None:
            sub.update(compare)
        sub["prefill"] = mode
        split.append(sub)
    return split


def summarize(folder, price=None):
    records = _records(folder)
    _folder_precision(records)
    _folder_gpu(records)
    rows = []
    for record in records:
        for sub in _mode_records(record):
            row = summarize_record(sub, price)
            row["prefill"] = sub["prefill"]
            rows.append(row)
    return rows


def _show(rows):
    print(f"{'B':>3} {'prefill':<6} {'kind':<5} {'total tok/s':>22} {'decode tok/s':>22} "
          f"{'tok/rnd':>8} {'active':>7} {'finish':>8} {'ms/rnd':>8} {'prefill':>8} {'share':>7}")
    for row in rows:
        for kind in KINDS:
            item = row[kind]
            total_mean, total = item["total_tok_s"]
            decode_mean, decode = item["decode_tok_s"]
            extra = ""
            if "short_width" in row:
                extra += f" widths={row['short_width']}/{row['cache_capacity']}"
            if "overhead_ms_per_round" in item:
                extra += f" overhead={item['overhead_ms_per_round']:.2f}"
            if "dollars_per_million_tokens" in item:
                extra += f" $/Mtok={item['dollars_per_million_tokens']:.4f}"
            print(f"{row['batch']:3d} {row['prefill']:<6} {kind:<5} "
                  f"{total_mean:8.2f} ({total[0]:.2f}, {total[1]:.2f}) "
                  f"{decode_mean:8.2f} ({decode[0]:.2f}, {decode[1]:.2f}) "
                  f"{item['tokens_per_round_per_row']:8.3f} {item['mean_active_rows']:7.2f} "
                  f"{item['mean_finish_seconds']:8.3f} {item['decode_ms_per_round']:8.2f} "
                  f"{item['prefill']:8.3f} {item['prefill_share']:7.3f}{extra}")
        print(f"{row['batch']:3d} {row['prefill']:<6} ratio total={row['ratio_total']:.3f} "
              f"decode={row['ratio_decode']:.3f} "
              f"differ={row['n_differ']} max_gap={row['max_logit_gap']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out")
    parser.add_argument("--price", type=float)
    args = parser.parse_args()
    try:
        if args.price is not None and args.price <= 0:
            raise ValueError(f"price must be positive, got {args.price}")
        records = _records(args.folder)
        precision = _folder_precision(records)
        gpu = _folder_gpu(records)
        rows = []
        for record in records:
            for sub in _mode_records(record):
                row = summarize_record(sub, args.price)
                row["prefill"] = sub["prefill"]
                rows.append(row)
        name = _summary_name(precision, args.out, gpu)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / name
    out.write_text(json.dumps(rows, indent=2) + "\n")
    _show(rows)


if __name__ == "__main__":
    main()
