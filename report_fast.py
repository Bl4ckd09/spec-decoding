import argparse
import json
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from report import RESULTS, _speed


def _differences(rows, reference):
    differences = {}
    for row in rows:
        prompt = row["prompt"]
        for i, (expected, actual) in enumerate(zip_longest(reference[prompt], row["token_ids"])):
            if expected != actual:
                differences[prompt] = i
                break
    return dict(prompts_diverged=len(differences), first_differing_positions=differences)


def summarize(folder):
    grouped = defaultdict(lambda: defaultdict(list))
    metrics = {}
    for file in sorted(folder.glob("*.json")):
        if not file.name.startswith(("hf-", "llama.cpp-")):
            continue
        rows = json.loads(file.read_text())
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"No benchmark rows in {file}")
        if file.name.endswith("-metrics-k0-t0.0.json"):
            metric, = rows
            metrics[metric["draft"]] = metric
        else:
            for row in rows:
                if row["temperature"] != 0:
                    raise ValueError(f"Expected greedy decoding in {file}")
                key = row["backend"], row["variant"], row["k"], row.get("min_confidence", 0.0)
                grouped[row["draft"]][key].append(row)
    if not grouped or metrics.keys() != grouped.keys():
        raise ValueError(f"Missing fast benchmark rows or metrics in {folder}")

    series = []
    for draft, configs in sorted(grouped.items()):
        plain_keys = [(backend, variant, 0, 0.0) for backend in ("hf", "hf-compiled")
                      for variant in ("plain_start", "plain_end")]
        reference_rows = configs.get(("hf-compiled", "plain_start", 0, 0.0), [])
        reference = {row["prompt"]: row["token_ids"] for row in reference_rows}
        smoke = len(reference) == 2
        ks = (4,) if smoke else (2, 4, 6, 8)
        spec_keys = [("hf-compiled", "spec", k, 0.0) for k in ks]
        llama_plain = ("llama.cpp", "plain", 0, 0.0)
        confidences = (0.3, 0.5, 0.7)
        if reference_rows and "min_confidence" in reference_rows[0]:
            spec_keys.extend(("hf-compiled", "spec", 8, p)
                             for p in ((0.5,) if smoke else confidences))
            if not smoke:
                plain_keys.append(llama_plain)
                spec_keys.append(("llama.cpp", "spec", 4, 0.0))
                spec_keys.extend(("llama.cpp", "spec", 8, p) for p in confidences)
        if len(reference) not in (2, 16) or configs.keys() != set(plain_keys + spec_keys):
            raise ValueError(f"Missing or unexpected configurations for {draft}")
        for config in configs.values():
            if len(config) != len(reference) or {row["prompt"] for row in config} != reference.keys():
                raise ValueError(f"Missing or duplicate prompts for {draft}")

        baselines = {}
        for backend in ("hf", "hf-compiled"):
            start, end = (configs[backend, variant, 0, 0.0] for variant in ("plain_start", "plain_end"))
            baselines[backend] = dict(
                decode_tokens_per_second=_speed(start + end),
                start_tokens_per_second=_speed(start), end_tokens_per_second=_speed(end),
                token_differences=dict(start=_differences(start, reference),
                                       end=_differences(end, reference)),
            )
        references = {"hf-compiled": reference}
        if llama_plain in configs:
            rows = configs[llama_plain]
            baselines["llama.cpp"] = dict(decode_tokens_per_second=_speed(rows),
                                          precision=rows[0]["precision"],
                                          **_differences(rows, reference))
            references["llama.cpp"] = {row["prompt"]: row["token_ids"] for row in rows}
        spec = []
        for backend, variant, k, min_confidence in spec_keys:
            rows = configs[backend, variant, k, min_confidence]
            drafted = sum(row["drafted"] for row in rows)
            accepted = sum(row["accepted"] for row in rows)
            if not 0 <= accepted <= drafted:
                raise ValueError(f"Invalid draft counts for {draft} / K={k}")
            speed = _speed(rows)
            baseline_names = (("llama", "llama.cpp"),) if backend == "llama.cpp" else (
                ("eager", "hf"), ("compiled", "hf-compiled"),
            )
            spec.append(dict(
                backend=backend, k=k, min_confidence=min_confidence,
                decode_tokens_per_second=speed, drafted=drafted, accepted=accepted,
                acceptance=accepted / drafted if drafted else None,
                **{f"speedup_vs_{name}_plain": speed / baselines[key]["decode_tokens_per_second"]
                   for name, key in baseline_names},
                **_differences(rows, references[backend]),
            ))
        series.append(dict(draft=draft, baselines=baselines, spec=spec, metrics=metrics[draft]))
    return dict(run=folder.name, series=series)


def chart(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = (2, 4, 6, 8)
    speed = "decode_tokens_per_second"
    comparison = json.loads((RESULTS / "summary.json").read_text())["series"]
    series = summary["series"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, entry in enumerate(series):
        draft = entry["draft"]
        compiled = [row for row in entry["spec"]
                    if row["backend"] == "hf-compiled" and row["min_confidence"] == 0]
        for backend, label, style in (
            ("hf-compiled", "This decoder, compiled", "o-"),
            ("llama.cpp", "llama.cpp", "o--"),
            ("hf", "This decoder, first version", "o:"),
        ):
            rows = compiled if backend == "hf-compiled" else [
                row for row in comparison if row["backend"] == backend
                and row["draft"] == draft and row["temperature"] == 0 and row["k"] in ks
            ]
            rows = sorted(rows, key=lambda row: row["k"])
            ax.plot([row["k"] for row in rows], [row[speed] for row in rows],
                    style, color=f"C{i}", label=f"{label} / {draft}")
    plain = sum(entry["baselines"]["hf-compiled"][speed] for entry in series) / len(series)
    ax.axhline(plain, color="0.4", linewidth=1, label="Compiled plain decoding (mean)")
    ax.set(xlabel="Draft block size (K)", ylabel="Decode tokens per second", xticks=ks, ylim=(0, None))
    ax.grid(axis="y", alpha=0.2)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.21, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="Fast benchmark result folder")
    args = parser.parse_args()
    try:
        summary = summarize(args.run)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    text = json.dumps(summary, indent=2)
    RESULTS.mkdir(exist_ok=True)
    chart(summary, RESULTS / "fast_chart.png")
    (RESULTS / "fast_summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
