import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


RESULTS = Path(__file__).resolve().parent.parent / "results"


def _read(folder):
    files = sorted(folder.glob("*.json"))
    files = [file for file in files if file.name != "summary.json"]
    if not files:
        raise ValueError(f"No benchmark result files in {folder}")
    rows = []
    for file in files:
        config = json.loads(file.read_text())
        if not isinstance(config, list) or not config:
            raise ValueError(f"No benchmark rows in {file}")
        rows.extend(config)
    return rows


def _speed(rows):
    seconds = sum(row["decode_seconds"] for row in rows)
    tokens = sum(row["tokens"] for row in rows)
    if not math.isfinite(seconds) or seconds <= 0 or tokens <= 0:
        raise ValueError("Missing or invalid decode measurements")
    return tokens / seconds


def summarize(rows, smoke=False):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        series = (row["backend"], row["draft"], row["precision"], row["temperature"])
        grouped[series][row["variant"], row["k"]].append(row)
    drafts = {"Qwen3-0.6B", "Qwen3-1.7B"}
    if smoke:
        drafts = {series[1] for series in grouped}
        if len(drafts) != 1:
            raise ValueError("A smoke run must contain exactly one draft")
    expected = {(backend, draft, temp) for backend, temps in
                [("hf", (0.0, 0.8)), ("llama.cpp", (0.0,))] for temp in temps for draft in drafts}
    actual = [(backend, draft, temp) for backend, draft, _, temp in grouped]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Missing or duplicate benchmark backend, draft or temperature")
    counts = (2,) if smoke else (2, 4, 6, 8)
    prompts = {f"{kind}-{i}" for kind in ("code", "chat") for i in range(1 if smoke else 8)}
    summary = []
    for (backend, draft, precision, temperature), configs in sorted(grouped.items()):
        if configs.keys() != {("plain_start", 0), ("plain_end", 0), *(("spec", k) for k in counts)}:
            raise ValueError(f"Missing or duplicate configuration for {backend} / {draft} / {temperature}")
        for config in configs.values():
            if len(config) != len(prompts) or {row["prompt"] for row in config} != prompts:
                raise ValueError(f"Missing or duplicate prompts for {backend} / {draft} / {temperature}")
        start, end = configs["plain_start", 0], configs["plain_end", 0]
        baseline = _speed(start + end)
        plain_tokens = {row["prompt"]: row["token_ids"] for row in start} if temperature == 0 else {}
        for k in counts:
            spec = configs["spec", k]
            drafted = sum(row["drafted"] for row in spec)
            accepted = sum(row["accepted"] for row in spec)
            if not 0 <= accepted <= drafted:
                raise ValueError(f"Invalid draft counts for {backend} / {draft} / K={k}")
            speed = _speed(spec)
            summary.append(dict(
                backend=backend, draft=draft, precision=precision, temperature=temperature, k=k,
                baseline_tokens_per_second=baseline, start_tokens_per_second=_speed(start),
                end_tokens_per_second=_speed(end), drift=_speed(end) / _speed(start) - 1,
                decode_tokens_per_second=speed, speedup=speed / baseline,
                drafted=drafted, accepted=accepted, acceptance=accepted / drafted if drafted else None,
                prompts_diverged=sum(row["token_ids"] != plain_tokens[row["prompt"]] for row in spec)
                if temperature == 0 else None,
                llama_version=spec[0].get("llama_version"),
            ))
    return summary


def chart(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    series = defaultdict(list)
    for row in summary:
        series[row["backend"], row["draft"], row["precision"], row["temperature"]].append(row)
    fig, (by_k, by_acceptance) = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for label, rows in series.items():
        line, = by_k.plot([row["k"] for row in rows], [row["speedup"] for row in rows],
                          "o-", label=" / ".join(map(str, label)))
        points = sorted((row["acceptance"], row["speedup"]) for row in rows
                        if row["acceptance"] is not None)
        if points:
            by_acceptance.plot(*zip(*points), "o-", color=line.get_color())
    by_k.set(xlabel="Draft block size (K)", ylabel="Decode speedup",
             xticks=sorted({row["k"] for row in summary}))
    by_acceptance.set(xlabel="Draft token acceptance", xlim=(-0.02, 1.02))
    by_acceptance.xaxis.set_major_formatter(PercentFormatter(1))
    for ax in (by_k, by_acceptance):
        ax.axhline(1, color="0.4", linestyle="--", linewidth=1)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(*by_k.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="*", help="Result folders, defaults to the latest full run")
    args = parser.parse_args()
    folders = args.runs or [max((path for path in RESULTS.glob("20*") if path.is_dir()), default=RESULTS)]
    try:
        summary = summarize([row for folder in folders for row in _read(folder)],
                            smoke=all(folder.name.startswith("smoke-") for folder in folders))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    chart(summary, RESULTS / "chart.png")
    names = [folder.name for folder in folders]
    source = dict(run=names[0]) if len(names) == 1 else dict(runs=names)
    (RESULTS / "summary.json").write_text(json.dumps(dict(**source, series=summary), indent=2) + "\n")


if __name__ == "__main__":
    main()
