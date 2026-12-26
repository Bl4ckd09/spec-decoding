import argparse
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from report import RESULTS, _speed


PLAIN = {"hf": "eager", "hf-compiled": "compiled", "llama.cpp": "llama"}


def _differences(rows, reference):
    positions, gaps = {}, []
    if reference is not None:
        for row in rows:
            prompt = row["prompt"]
            expected, actual = reference[prompt], row["token_ids"]
            if expected == actual:
                continue
            mismatch = row.get("first_mismatch")
            position = (mismatch["position"] if mismatch else
                        next(i for i, (a, b) in enumerate(zip_longest(expected, actual)) if a != b))
            positions[prompt] = min(positions.get(prompt, position), position)
            if mismatch and mismatch["plain_top2_logit_gap"] is not None:
                gaps.append(mismatch["plain_top2_logit_gap"])
    return dict(prompts_diverged=len(positions) if reference is not None else None,
                first_differing_positions=positions, largest_plain_top2_logit_gap=max(gaps, default=None))


def _stats(rows, reference):
    drafted = sum(row["drafted"] for row in rows)
    accepted = sum(row["accepted"] for row in rows)
    if not 0 <= accepted <= drafted:
        raise ValueError("Invalid draft acceptance counts")
    rounds = sum(row["rounds"] for row in rows) if all("rounds" in row for row in rows) else None
    tokens = sum(row["tokens"] for row in rows)
    round_tokens = tokens
    if rows[0]["k"]:
        if rows[0]["backend"] == "llama.cpp" and rounds is not None:
            # llama.cpp counts accepted verifier tokens and one target token per verification step.
            round_tokens = accepted + rounds
        else:
            round_tokens -= len(rows)
    histogram = Counter()
    for row in rows:
        histogram.update({int(k): n for k, n in row.get("accepted_histogram", {}).items()})
    return dict(precision=rows[0]["precision"], prompts=len({row["prompt"] for row in rows}),
                tokens=tokens, decode_tokens_per_second=_speed(rows), rounds=rounds,
                drafted=drafted, accepted=accepted, acceptance=accepted / drafted if drafted else None,
                tokens_per_round=round_tokens / rounds if rounds else None,
                accepted_histogram=dict(sorted(histogram.items())), **_differences(rows, reference))


def _scope(configs, mixed):
    references = {}
    for key in (("hf-compiled", "plain_start", 0, 0.0, None), ("llama.cpp", "plain", 0, 0.0, None)):
        if key in configs:
            references[key[0]] = {row["prompt"]: row["token_ids"] for row in configs[key]}
    baselines = {}
    for backend, name in PLAIN.items():
        plain = {variant: rows for (source, variant, k, temperature, _), rows in configs.items()
                 if source == backend and not k and not temperature}
        if plain:
            reference = references.get("llama.cpp" if backend == "llama.cpp" else "hf-compiled")
            baselines[name] = _stats([row for rows in plain.values() for row in rows], reference)
            if len(plain) > 1:
                baselines[name]["phases"] = {phase: _stats(rows, reference) for phase, rows in plain.items()}
    spec = []
    for (backend, _, k, temperature, draft), rows in sorted(configs.items()):
        if not k:
            continue
        reference = references.get(backend) if not temperature else None
        stats = _stats(rows, reference)
        speed = stats["decode_tokens_per_second"]
        spec.append(dict(backend=backend, k=k, temperature=temperature,
                         **({"draft": draft} if mixed else {}), **stats,
                         **{key: rows[0][key] for key in ("llama_version", "llama_revision")
                            if key in rows[0]},
                         **{f"speedup_vs_{name}_plain": speed / baselines[name]["decode_tokens_per_second"]
                            if name in baselines else None for name in PLAIN.values()}))
    return dict(baselines=baselines, spec=spec)


def summarize(folder):
    configs = {}
    metrics = {}
    drafts = set()
    prompt_kinds = None
    for file in sorted(folder.glob("*.json")):
        if not file.name.startswith(("hf-", "llama.cpp-")):
            continue
        rows = json.loads(file.read_text())
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"No benchmark rows in {file}")
        if file.name.endswith("-metrics-k0-t0.0.json"):
            metric, = rows
            draft = metric["draft"]
            if draft in metrics:
                raise ValueError(f"Duplicate metrics for {draft} in {file}")
            metrics[draft] = metric
            drafts.add(draft)
            continue
        backend, variant, k, temperature, draft = (
            rows[0][field] for field in ("backend", "variant", "k", "temperature", "draft")
        )
        # Plain runs are shared references, regardless of the sweep's draft label.
        key = backend, variant, k, temperature, draft if k else None
        kinds = {row["prompt"]: row["kind"] for row in rows}
        if key in configs or len(kinds) != len(rows) or (prompt_kinds is not None and kinds != prompt_kinds):
            raise ValueError(f"Duplicate configuration or missing, duplicate or reclassified prompts in {file}")
        configs[key] = rows
        drafts.add(draft)
        prompt_kinds = kinds
    if not configs:
        raise ValueError(f"No benchmark rows in {folder}")
    mixed = len(drafts) > 1
    identity = (dict(drafts=sorted(drafts), metrics=metrics) if mixed else
                dict(draft=next(iter(drafts)), metrics=next(iter(metrics.values()), None)))
    return dict(run=folder.name, **identity, **_scope(configs, mixed), by_kind={
                    kind: _scope({key: [row for row in rows if row["kind"] == kind]
                                  for key, rows in configs.items()}, mixed)
                    for kind in sorted(set(prompt_kinds.values()))
                })


def _show(summary):
    def fmt(value, format_spec):
        return "-" if value is None else format(value, format_spec)

    drafts = summary.get("drafts")
    width = max(len("Draft"), *map(len, drafts)) if drafts else 0

    def draft_column(value):
        return f"{value:<{width}} " if width else ""

    print(f"{'Prompts':<8} {draft_column('Draft')}{'Decoder':<21} {'K':>2} {'Temp':>4} {'tok/s':>7} {'vs eager':>8}"
          f" {'vs comp':>7} {'vs llama':>8} {'Accept':>7} {'tok/round':>9} {'Diverged':>8} {'Max gap':>7}")
    for kind, scope in [("all", summary), *summary["by_kind"].items()]:
        entries = [(f"{name} plain", "-", "-", row) for name, row in scope["baselines"].items()]
        entries.extend((row["backend"], row["k"], f'{row["temperature"]:g}', row) for row in scope["spec"])
        for decoder, k, temp, row in entries:
            ratios = [fmt(row.get(f"speedup_vs_{name}_plain"), ".2f") for name in PLAIN.values()]
            count = row["prompts_diverged"]
            diverged = "-" if count is None else f'{count}/{row["prompts"]}'
            print(f"{kind:<8} {draft_column(row.get('draft', '-'))}{decoder + ' ' + row['precision']:<21} "
                  f"{k:>2} {temp:>4} "
                  f"{row['decode_tokens_per_second']:7.2f} {ratios[0]:>8} {ratios[1]:>7} {ratios[2]:>8} "
                  f"{fmt(row['acceptance'], '.1%'):>7} {fmt(row['tokens_per_round'], '.2f'):>9} "
                  f"{diverged:>8} {fmt(row['largest_plain_top2_logit_gap'], '.4g'):>7}")
    timings = summary["metrics"]
    for draft, metrics in timings.items() if drafts else [("", timings)]:
        if metrics:
            label = f"{draft}, " if draft else ""
            print(f"Median pass wall time ({label}{metrics['repeats']} repeats): "
                  f"draft {metrics['draft_propose_wall_ms']:.2f} ms, "
                  f"target verify {metrics['target_verify_wall_ms']:.2f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="DFlash or DSpark benchmark result folder")
    args = parser.parse_args()
    try:
        summary = summarize(args.run)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    if args.run.name.startswith("dspark-int4-"):
        name = "dspark_int4"
    elif args.run.name.startswith("dspark-"):
        name = "dspark"
    else:
        name = "dflash"
    (RESULTS / f"{name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _show(summary)


if __name__ == "__main__":
    main()
