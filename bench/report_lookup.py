import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from report import RESULTS


BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
KINDS = ("plain", "dspark", "copy")


def _bootstrap_speedup(base_s, other_s, *, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    n = len(base_s)
    idx = rng.integers(0, n, size=(n_resamples, n))
    ratios = base_s[idx].sum(axis=1) / other_s[idx].sum(axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return [float(lo), float(hi)]


def _load_set(path):
    data = json.loads(path.read_text())
    if not data.get("runs"):
        raise ValueError(f"No runs in {path}")
    return data


def _runs(data, kind):
    runs = [run for run in data["runs"] if run["kind"] == kind]
    if not runs:
        raise ValueError(f"{data.get('set')} is missing a {kind} run")
    return runs


def _tokens(run):
    return sum(len(output) for output in run["outputs"])


def _seconds(run, whole):
    total = 0.0
    for stats in run["stats"]:
        total += stats["seconds"]
        if whole:
            total += stats["prefill_seconds"]
    return total


def _kind_summary(runs):
    decode = [_tokens(run) / _seconds(run, False) for run in runs]
    whole = [_tokens(run) / _seconds(run, True) for run in runs]
    tokens = sum(_tokens(run) for run in runs) / len(runs)
    rounds = sum(sum(stats["rounds"] for stats in run["stats"]) for run in runs) / len(runs)
    copy_rounds = sum(sum(stats.get("copy_rounds", 0) for stats in run["stats"]) for run in runs) / len(runs)
    copy_accepted = sum(sum(stats.get("copy_accepted", 0) for stats in run["stats"]) for run in runs) / len(runs)
    return dict(
        decode_tok_s=sum(decode) / len(decode),
        decode_tok_s_runs=decode,
        whole_tok_s=sum(whole) / len(whole),
        whole_tok_s_runs=whole,
        tokens_per_round=(tokens / rounds) if rounds else None,
        copy_round_share=(copy_rounds / rounds) if rounds else 0.0,
        accepted_per_copy_round=(copy_accepted / copy_rounds) if copy_rounds else 0.0,
        rounds=rounds,
        copy_rounds=copy_rounds,
    )


def _prompt_seconds(runs, whole=False):
    n = len(runs[0]["stats"])
    out = []
    for i in range(n):
        values = []
        for run in runs:
            stats = run["stats"][i]
            values.append(stats["seconds"] + (stats["prefill_seconds"] if whole else 0.0))
        out.append(sum(values) / len(values))
    return np.array(out, dtype=np.float64)


def _speedups(plain_runs, dspark_runs, copy_runs):
    plain = _prompt_seconds(plain_runs)
    dspark = _prompt_seconds(dspark_runs)
    copy = _prompt_seconds(copy_runs)
    per_prompt = [float(d / c) if c else None for d, c in zip(dspark, copy)]
    finite = [value for value in per_prompt if value is not None]
    return dict(
        dspark_over_plain=float(plain.sum() / dspark.sum()) if dspark.sum() else None,
        copy_over_plain=float(plain.sum() / copy.sum()) if copy.sum() else None,
        copy_over_dspark=float(dspark.sum() / copy.sum()) if copy.sum() else None,
        copy_over_dspark_ci95=_bootstrap_speedup(dspark, copy) if copy.sum() else None,
        copy_over_dspark_median=float(median(finite)) if finite else None,
        copy_over_dspark_min=float(min(finite)) if finite else None,
        copy_over_dspark_max=float(max(finite)) if finite else None,
        prompts_slower=int(sum(c > d for c, d in zip(copy, dspark))),
        per_prompt=per_prompt,
    )


def _subset(data, kind):
    indexes = [i for i, prompt in enumerate(data["prompts"]) if prompt["kind"] == kind]
    if not indexes:
        return None
    sliced = dict(data)
    sliced["prompts"] = [data["prompts"][i] for i in indexes]
    sliced["runs"] = []
    for run in data["runs"]:
        sliced["runs"].append(dict(
            kind=run["kind"],
            outputs=[run["outputs"][i] for i in indexes],
            stats=[run["stats"][i] for i in indexes],
        ))
    return sliced


def _summarize_data(data):
    kinds = {kind: _kind_summary(_runs(data, kind)) for kind in KINDS}
    compare = data.get("compare") or {}
    gaps = []
    differs = {}
    for name in ("dspark", "copy"):
        row = compare.get(name) or {}
        differs[name] = row.get("n_differ")
        if row.get("max_gap") is not None:
            gaps.append(row["max_gap"])
    return dict(
        prompts=len(data["prompts"]),
        kinds=kinds,
        speedups=_speedups(_runs(data, "plain"), _runs(data, "dspark"), _runs(data, "copy")),
        n_differ=differs,
        largest_gap=max(gaps) if gaps else None,
        dspark_runs_identical=compare.get("dspark_runs_identical"),
        copy_runs_identical=compare.get("copy_runs_identical"),
        gpu_name=data.get("gpu_name"),
        precision=data.get("precision"),
        peak_memory_bytes=data.get("peak_memory_bytes"),
        config=data.get("config"),
    )


def summarize(folder):
    folder = Path(folder)
    sets = {}
    for name in ("edits", "prompts48"):
        path = folder / f"{name}.json"
        if path.is_file():
            data = _load_set(path)
            entry = _summarize_data(data)
            if name == "prompts48":
                split = {}
                for kind in ("code", "chat"):
                    subset = _subset(data, kind)
                    if subset is not None:
                        split[kind] = _summarize_data(subset)
                entry["split"] = split
            sets[name] = entry
    if not sets:
        raise ValueError(f"No lookup result files in {folder}")
    return dict(run=folder.name, sets=sets, bootstrap_resamples=BOOTSTRAP_RESAMPLES,
                bootstrap_seed=BOOTSTRAP_SEED)


def _show_kind(label, summary):
    print(f"{label} {summary['gpu_name']}")
    for kind in KINDS:
        row = summary["kinds"][kind]
        decode_runs = " ".join(f"{value:.2f}" for value in row["decode_tok_s_runs"])
        whole_runs = " ".join(f"{value:.2f}" for value in row["whole_tok_s_runs"])
        print(
            f"  {kind:6} decode {row['decode_tok_s']:.2f} tok/s ({decode_runs})  "
            f"whole {row['whole_tok_s']:.2f} tok/s ({whole_runs})  "
            f"tok/round {row['tokens_per_round']:.2f}  "
            f"copy {row['copy_round_share']:.1%}  "
            f"acc/copy {row['accepted_per_copy_round']:.2f}"
        )
    speed = summary["speedups"]
    lo, hi = speed["copy_over_dspark_ci95"]
    print(
        f"  speedup dspark/plain {speed['dspark_over_plain']:.2f}x  "
        f"copy/plain {speed['copy_over_plain']:.2f}x  "
        f"copy/dspark {speed['copy_over_dspark']:.2f}x "
        f"[{lo:.2f}x, {hi:.2f}x]  "
        f"median {speed['copy_over_dspark_median']:.2f}x  "
        f"range [{speed['copy_over_dspark_min']:.2f}x, {speed['copy_over_dspark_max']:.2f}x]  "
        f"slower {speed['prompts_slower']}"
    )
    print(
        f"  differ dspark {summary['n_differ']['dspark']} copy {summary['n_differ']['copy']}  "
        f"largest gap {summary['largest_gap']}  "
        f"identical dspark {summary['dspark_runs_identical']} copy {summary['copy_runs_identical']}"
    )


def _show(summary):
    for name, entry in summary["sets"].items():
        _show_kind(name, entry)
        for kind, split in (entry.get("split") or {}).items():
            _show_kind(f"{name}/{kind}", split)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Lookup result folder")
    parser.add_argument("--out")
    args = parser.parse_args()
    try:
        summary = summarize(args.folder)
        name = "lookup_summary.json" if args.out is None else args.out
        if not name or "/" in name or "\\" in name or Path(name).name != name:
            raise ValueError(f"out must be a file name, got {name!r}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / name
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    _show(summary)


if __name__ == "__main__":
    main()
