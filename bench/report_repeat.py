import argparse
import json
import re
from pathlib import Path

import numpy as np

from report import _speed
from repeat_evidence import check_record, check_row, digest


BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
_REPEAT_DIR = re.compile(r"^r(\d+)$")


def _config_name(backend, k):
    if k == 0:
        if backend == "hf":
            return "eager_plain"
        if backend == "hf-compiled":
            return "compiled_plain"
        raise ValueError(f"Unsupported plain backend: {backend}")
    return f"dspark_k{k}"


def _read_repeats(folder):
    folder = Path(folder)
    repeat_dirs = []
    for path in folder.iterdir():
        if path.is_dir():
            match = _REPEAT_DIR.match(path.name)
            if match:
                repeat_dirs.append((int(match.group(1)), path))
    repeat_dirs.sort(key=lambda item: item[0])
    if not repeat_dirs:
        raise ValueError(f"No repeat directories (r0, r1, ...) in {folder}")

    hashes = {}
    repeats = []
    repeat_names = []
    expected_configs = None
    expected_kinds = None
    precision = None
    draft = None

    for _, r_dir in repeat_dirs:
        files = sorted(r_dir.glob("*.json"))
        if not files:
            raise ValueError(f"No benchmark result files in {r_dir}")
        configs = {}
        for file in files:
            data = file.read_bytes()
            hashes[str(file.relative_to(folder))] = digest(data)
            rows = json.loads(data)
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"No benchmark rows in {file}")
            backend = rows[0]["backend"]
            k = rows[0]["k"]
            check_row(rows[0], backend, k)
            name = _config_name(backend, k)
            if name in configs:
                raise ValueError(f"Duplicate configuration {name} in {r_dir}")
            row_precision = rows[0]["precision"]
            row_draft = rows[0]["draft"]
            if precision is None:
                precision = row_precision
            elif row_precision != precision:
                raise ValueError(f"Mismatched precision {row_precision!r} vs {precision!r} in {file}")
            if draft is None:
                draft = row_draft
            elif row_draft != draft:
                raise ValueError(f"Mismatched draft {row_draft!r} vs {draft!r} in {file}")

            kinds = {}
            for row in rows:
                check_row(row, backend, k)
                if row["precision"] != precision:
                    raise ValueError(f"Mismatched precision in {file}")
                prompt = row["prompt"]
                if prompt in kinds:
                    raise ValueError(f"Duplicate prompt {prompt!r} in {file}")
                kinds[prompt] = row["kind"]
            if expected_kinds is None:
                expected_kinds = kinds
            elif kinds != expected_kinds:
                missing = sorted(set(expected_kinds) - set(kinds))
                extra = sorted(set(kinds) - set(expected_kinds))
                raise ValueError(
                    f"Prompt mismatch in {file} (missing={missing}, extra={extra})"
                )
            configs[name] = rows

        config_keys = set(configs)
        if expected_configs is None:
            expected_configs = config_keys
        elif config_keys != expected_configs:
            raise ValueError(f"Config mismatch in {r_dir}: {sorted(config_keys)} vs {sorted(expected_configs)}")

        repeats.append(configs)
        repeat_names.append(r_dir.name)

    if (repeat_names != [f"r{i}" for i in range(len(repeats))]
            or len(expected_configs) != 3 or not {"eager_plain", "compiled_plain"} <= expected_configs):
        raise ValueError("Incomplete repeats or configuration set")
    spec, = expected_configs - {"eager_plain", "compiled_plain"}
    evidence = check_record(folder, hashes, repeats, repeat_names, precision, repeats[0][spec][0]["k"])
    return repeat_names, repeats, expected_kinds, precision, draft, evidence


def _differences(repeats):
    spec, = set(repeats[0]) - {"eager_plain", "compiled_plain"}
    counts = {key: [] for key in ("eager_plain", "compiled_plain", "first_spec_repeat")}
    first = {row["prompt"]: row["token_ids"] for row in repeats[0][spec]}
    for rep in repeats:
        outputs = {name: {r["prompt"]: r["token_ids"] for r in rows} for name, rows in rep.items()}
        outputs["first_spec_repeat"] = first
        for key in counts:
            counts[key].append(sum(tokens != outputs[key][prompt]
                                   for prompt, tokens in outputs[spec].items()))
    return counts


def _acceptance(rows):
    drafted = sum(row.get("drafted", 0) for row in rows)
    accepted = sum(row.get("accepted", 0) for row in rows)
    if not 0 <= accepted <= drafted:
        raise ValueError(f"Invalid draft acceptance counts: accepted={accepted}, drafted={drafted}")
    return accepted / drafted if drafted else None


def _pool_by_prompt(repeat_rows_list, prompts):
    tokens = np.zeros(len(prompts), dtype=np.float64)
    seconds = np.zeros(len(prompts), dtype=np.float64)
    index = {prompt: i for i, prompt in enumerate(prompts)}
    for rows in repeat_rows_list:
        for row in rows:
            i = index.get(row["prompt"])
            if i is not None:
                tokens[i] += row["tokens"]
                seconds[i] += row["decode_seconds"]
    return tokens, seconds


def _bootstrap_speedup(groups, *, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    tot_t_spec = np.zeros(n_resamples, dtype=np.float64)
    tot_s_spec = np.zeros(n_resamples, dtype=np.float64)
    tot_t_plain = np.zeros(n_resamples, dtype=np.float64)
    tot_s_plain = np.zeros(n_resamples, dtype=np.float64)
    for t_spec, s_spec, t_plain, s_plain in groups:
        n = len(t_spec)
        idx = rng.integers(0, n, size=(n_resamples, n))
        tot_t_spec += t_spec[idx].sum(axis=1)
        tot_s_spec += s_spec[idx].sum(axis=1)
        tot_t_plain += t_plain[idx].sum(axis=1)
        tot_s_plain += s_plain[idx].sum(axis=1)
    ratios = (tot_t_spec / tot_s_spec) / (tot_t_plain / tot_s_plain)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return [float(lo), float(hi)]


def _config_sort_key(name):
    if name == "eager_plain":
        return (0, 0, name)
    if name == "compiled_plain":
        return (1, 0, name)
    return (2, 0, name)


def _summarize_scope(repeats, prompt_kinds, kinds_filter, n_resamples, seed):
    kinds_set = set(kinds_filter)
    prompts_by_kind = {
        kind: sorted(prompt for prompt, k in prompt_kinds.items() if k == kind)
        for kind in kinds_filter
    }
    n_prompts = sum(len(p) for p in prompts_by_kind.values())

    config_names = sorted(repeats[0].keys(), key=_config_sort_key)
    filtered = {
        name: [[row for row in rep[name] if row["kind"] in kinds_set] for rep in repeats]
        for name in config_names
    }

    configs_summary = {}
    for name in config_names:
        rep_lists = filtered[name]
        sample = rep_lists[0][0]
        speeds = [_speed(rows) for rows in rep_lists]
        all_rows = [row for rows in rep_lists for row in rows]
        pooled_speed = _speed(all_rows)
        acc_per_rep = [_acceptance(rows) for rows in rep_lists]
        acc_pooled = _acceptance(all_rows)
        configs_summary[name] = {
            "backend": sample["backend"],
            "variant": sample["variant"],
            "k": sample["k"],
            "speed_per_repeat": speeds,
            "speed_mean": float(np.mean(speeds)),
            "speed_min": float(np.min(speeds)),
            "speed_max": float(np.max(speeds)),
            "speed_pooled": pooled_speed,
            "acceptance_per_repeat": None if all(a is None for a in acc_per_rep) else acc_per_rep,
            "acceptance_pooled": acc_pooled,
        }

    for name in config_names:
        if configs_summary[name]["k"] == 0:
            continue
        spec_entry = configs_summary[name]
        for base_name in ("eager_plain", "compiled_plain"):
            if base_name not in configs_summary:
                spec_entry[f"speedup_vs_{base_name}"] = None
                continue
            base_entry = configs_summary[base_name]
            per_repeat = [
                s / b for s, b in zip(spec_entry["speed_per_repeat"], base_entry["speed_per_repeat"])
            ]
            pooled = spec_entry["speed_pooled"] / base_entry["speed_pooled"]
            groups = []
            for kind in kinds_filter:
                kind_prompts = prompts_by_kind[kind]
                t_spec, s_spec = _pool_by_prompt(filtered[name], kind_prompts)
                t_plain, s_plain = _pool_by_prompt(filtered[base_name], kind_prompts)
                groups.append((t_spec, s_spec, t_plain, s_plain))
            ci95 = _bootstrap_speedup(groups, n_resamples=n_resamples, seed=seed)
            spec_entry[f"speedup_vs_{base_name}"] = {
                "per_repeat": per_repeat,
                "pooled": pooled,
                "ci95": ci95,
            }

    return {"prompts": n_prompts, "configs": configs_summary}


def summarize(folder, *, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    folder = Path(folder)
    repeat_names, repeats, prompt_kinds, precision, draft, evidence = _read_repeats(folder)
    all_kinds = sorted(set(prompt_kinds.values()))
    all_scope = _summarize_scope(repeats, prompt_kinds, all_kinds, n_resamples, seed)
    by_kind = {
        kind: _summarize_scope(repeats, prompt_kinds, [kind], n_resamples, seed)
        for kind in all_kinds
    }
    return {
        "run": folder.name,
        "evidence": evidence,
        "dspark_outputs_differing_from": _differences(repeats),
        "precision": precision,
        "draft": draft,
        "repeats": repeat_names,
        "n_repeats": len(repeat_names),
        "bootstrap_resamples": n_resamples,
        "bootstrap_seed": seed,
        **all_scope,
        "by_kind": by_kind,
    }


def _show(summary):
    print("Evidence:", summary["evidence"]["status"])
    print("DSpark outputs differing by repeat:", summary["dspark_outputs_differing_from"])
    def fmt_opt(value, spec):
        return "-" if value is None else format(value, spec)

    print(
        f"Run: {summary['run']} | precision={summary['precision']} | "
        f"repeats={summary['n_repeats']} | prompts={summary['prompts']}"
    )
    print(
        f"{'Scope':<6} {'Config':<16} {'Mean':>7} {'Min':>7} {'Max':>7} {'Accept':>7}  "
        f"{'Per-repeat tok/s'}"
    )
    for scope_name, scope in [("all", summary), *summary["by_kind"].items()]:
        for cfg_name, cfg in scope["configs"].items():
            per_rep = ", ".join(f"{s:.2f}" for s in cfg["speed_per_repeat"])
            print(
                f"{scope_name:<6} {cfg_name:<16} {cfg['speed_mean']:7.2f} "
                f"{cfg['speed_min']:7.2f} {cfg['speed_max']:7.2f} "
                f"{fmt_opt(cfg['acceptance_pooled'], '.1%'):>7}  [{per_rep}]"
            )
    print()
    print(f"{'Scope':<6} {'Config':<16} {'Baseline':<15} {'Pooled':>7} {'95% CI':>17}  {'Per-repeat'}")
    for scope_name, scope in [("all", summary), *summary["by_kind"].items()]:
        for cfg_name, cfg in scope["configs"].items():
            if cfg["k"] == 0:
                continue
            for base_name in ("eager_plain", "compiled_plain"):
                sp = cfg.get(f"speedup_vs_{base_name}")
                if sp is None:
                    continue
                lo, hi = sp["ci95"]
                per_rep = ", ".join(f"{v:.2f}x" for v in sp["per_repeat"])
                print(
                    f"{scope_name:<6} {cfg_name:<16} {base_name:<15} "
                    f"{sp['pooled']:6.2f}x [{lo:5.2f}x, {hi:5.2f}x]  [{per_rep}]"
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="Repeat benchmark result folder")
    args = parser.parse_args()
    try:
        summary = summarize(args.run)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    out_path = args.run / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _show(summary)
    print(out_path)


if __name__ == "__main__":
    main()
