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
        tokens = [dict(position=i, plain_compiled=expected, actual=actual)
                  for i, (expected, actual) in enumerate(zip_longest(reference[prompt], row["token_ids"]))
                  if expected != actual]
        if tokens:
            differences[prompt] = tokens
    return differences


def summarize(folder):
    grouped = defaultdict(lambda: defaultdict(list))
    metrics = {}
    for file in sorted(folder.glob("hf-*.json")):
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
                grouped[row["draft"]][row["backend"], row["variant"], row["k"]].append(row)
    if not grouped or metrics.keys() != grouped.keys():
        raise ValueError(f"Missing fast benchmark rows or metrics in {folder}")

    series = []
    for draft, configs in sorted(grouped.items()):
        compiled_start = ("hf-compiled", "plain_start", 0)
        plain_keys = [(backend, variant, 0) for backend in ("hf", "hf-compiled")
                      for variant in ("plain_start", "plain_end")]
        reference_rows = configs.get(compiled_start, [])
        reference = {row["prompt"]: row["token_ids"] for row in reference_rows}
        ks = (4,) if len(reference) == 2 else (2, 4, 6, 8)
        spec_keys = [("hf-compiled", "spec", k) for k in ks]
        if len(reference) not in (2, 16) or configs.keys() != set(plain_keys + spec_keys):
            raise ValueError(f"Missing or unexpected configurations for {draft}")
        for config in configs.values():
            if len(config) != len(reference) or {row["prompt"] for row in config} != reference.keys():
                raise ValueError(f"Missing or duplicate prompts for {draft}")

        baselines = {}
        for backend in ("hf", "hf-compiled"):
            start, end = (configs[backend, variant, 0] for variant in ("plain_start", "plain_end"))
            baselines[backend] = dict(
                decode_tokens_per_second=_speed(start + end),
                start_tokens_per_second=_speed(start), end_tokens_per_second=_speed(end),
                token_differences=dict(start=_differences(start, reference),
                                       end=_differences(end, reference)),
            )
        spec = []
        for key in spec_keys:
            rows = configs[key]
            drafted = sum(row["drafted"] for row in rows)
            accepted = sum(row["accepted"] for row in rows)
            if not 0 <= accepted <= drafted:
                raise ValueError(f"Invalid draft counts for {draft} / K={key[2]}")
            speed = _speed(rows)
            differences = _differences(rows, reference)
            spec.append(dict(
                k=key[2], decode_tokens_per_second=speed, drafted=drafted, accepted=accepted,
                acceptance=accepted / drafted if drafted else None,
                speedup_vs_eager_plain=speed / baselines["hf"]["decode_tokens_per_second"],
                speedup_vs_compiled_plain=speed / baselines["hf-compiled"]["decode_tokens_per_second"],
                prompts_diverged=len(differences), token_differences=differences,
            ))
        series.append(dict(draft=draft, baselines=baselines, spec=spec, metrics=metrics[draft]))
    return dict(run=folder.name, series=series)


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
    (RESULTS / "fast_summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
