import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from report import RESULTS


BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
NS = (2, 3, 4, 6, 8)
LIMITS = (16, 32)
MAIN_N = 4
MAIN_LIMIT = 16
DRAFT_CONTEXT = 8


def find_copy(tokens, n, limit):
    if limit <= 0 or n <= 0 or len(tokens) <= n:
        return []
    best_end = None
    max_len = min(16, len(tokens) - 1)
    for length in range(n, max_len + 1):
        suffix = tokens[-length:]
        latest = None
        for start in range(len(tokens) - length):
            if tokens[start:start + length] == suffix:
                latest = start
        if latest is not None:
            best_end = latest + length
    if best_end is None:
        return []
    return list(tokens[best_end:best_end + limit])


def _check_ms(step_ms, size):
    if f"check_{size}" in step_ms:
        return float(step_ms[f"check_{size}"])
    check = step_ms.get("check", step_ms)
    if size in check:
        return float(check[size])
    return float(check[str(size)])


def _prefix_match(proposed, answer, start):
    matched = 0
    for offset, token in enumerate(proposed):
        nxt = start + offset
        if nxt >= len(answer) or token != answer[nxt]:
            break
        matched += 1
    return matched


def simulate(problem, step_ms, n, limit):
    prompt = list(problem["prompt_ids"])
    answer = list(problem["answer_ids"])
    accept = list(problem["accept_at"])
    draft_ms = float(step_ms["draft"])
    rounds = copy_rounds = copied = copied_run = 0
    ms = 0.0
    if len(answer) <= 1:
        return dict(rounds=0, copy_rounds=0, copied_tokens=0, copied_run_tokens=0, ms=0.0)
    t = 0
    draft_seen = 0
    while t < len(answer) - 1:
        remaining = len(answer) - 1 - t
        copied_here = find_copy(prompt + answer[:t + 1], n, limit) if limit else []
        if copied_here:
            matched = min(_prefix_match(copied_here, answer, t + 1), remaining)
            emit = remaining if matched == remaining else matched + 1
            copy_rounds += 1
            copied += matched
            copied_run += emit
            ms += _check_ms(step_ms, limit + 1)
        else:
            unread = t - draft_seen
            passes = max(1, (unread + DRAFT_CONTEXT - 1) // DRAFT_CONTEXT)
            draft_seen = t
            matched = min(accept[t], remaining)
            emit = remaining if matched == remaining else matched + 1
            ms += _check_ms(step_ms, 8) + passes * draft_ms
        t += emit
        rounds += 1
    return dict(rounds=rounds, copy_rounds=copy_rounds, copied_tokens=copied,
                copied_run_tokens=copied_run, ms=ms)


def _bootstrap_speedup(base_ms, copy_ms, *, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    n = len(base_ms)
    idx = rng.integers(0, n, size=(n_resamples, n))
    ratios = base_ms[idx].sum(axis=1) / copy_ms[idx].sum(axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return [float(lo), float(hi)]


def _load(folder):
    path = Path(folder) / "probe.json"
    data = json.loads(path.read_text())
    problems = data["problems"]
    if not problems:
        raise ValueError(f"No problems in {path}")
    if not data.get("step_ms"):
        raise ValueError(f"Missing step_ms in {path}")
    return data


def _measured(problems):
    tokens = sum(len(row["answer_ids"]) for row in problems)
    seconds = sum(row["stats"]["seconds"] for row in problems)
    drafted = sum(row["stats"].get("drafted", 0) for row in problems)
    accepted = sum(row["stats"].get("accepted", 0) for row in problems)
    tok_s = tokens / seconds if seconds else None
    acceptance = accepted / drafted if drafted else None
    return dict(tokens=tokens, seconds=seconds, tok_s=tok_s, acceptance=acceptance,
                rounds=sum(row["stats"]["rounds"] for row in problems))


def summarize(folder):
    data = _load(folder)
    problems = data["problems"]
    step_ms = data["step_ms"]
    measured = _measured(problems)
    base = [simulate(row, step_ms, MAIN_N, 0) for row in problems]
    matched = sum(sim["rounds"] == row["stats"]["rounds"] for sim, row in zip(base, problems))
    settings = []
    tokens = np.array([len(row["answer_ids"]) for row in problems], dtype=np.float64)
    base_ms = np.array([sim["ms"] for sim in base], dtype=np.float64)
    base_tok_s = float(tokens.sum() / (base_ms.sum() / 1000.0)) if base_ms.sum() else None
    for n in NS:
        for limit in LIMITS:
            sims = [simulate(row, step_ms, n, limit) for row in problems]
            copy_ms = np.array([sim["ms"] for sim in sims], dtype=np.float64)
            tok_s = float(tokens.sum() / (copy_ms.sum() / 1000.0)) if copy_ms.sum() else None
            speedup = float(base_ms.sum() / copy_ms.sum()) if copy_ms.sum() else None
            rounds = sum(sim["rounds"] for sim in sims)
            copy_rounds = sum(sim["copy_rounds"] for sim in sims)
            copied = sum(sim["copied_tokens"] for sim in sims)
            per_problem = [
                (b["ms"] / c["ms"]) if c["ms"] else None
                for b, c in zip(base, sims)
            ]
            entry = dict(
                n=n, limit=limit, tok_s=tok_s, speedup=speedup,
                ci95=_bootstrap_speedup(base_ms, copy_ms) if copy_ms.sum() else None,
                copy_round_share=(copy_rounds / rounds) if rounds else 0.0,
                tokens_per_copy_round=(copied / copy_rounds) if copy_rounds else 0.0,
                rounds=rounds, copy_rounds=copy_rounds, copied_tokens=copied,
            )
            if n == MAIN_N and limit == MAIN_LIMIT:
                finite = [value for value in per_problem if value is not None]
                answer_tokens = int(tokens.sum())
                copied_run = sum(sim["copied_run_tokens"] for sim in sims)
                entry.update(
                    speedup_median=float(median(finite)) if finite else None,
                    speedup_min=float(min(finite)) if finite else None,
                    speedup_max=float(max(finite)) if finite else None,
                    copied_run_share=(copied_run / answer_tokens) if answer_tokens else 0.0,
                )
            settings.append(entry)
    return dict(
        run=Path(folder).name,
        problems=len(problems),
        measured=measured,
        dspark_only=dict(
            matched_problems=matched,
            simulated_rounds=sum(sim["rounds"] for sim in base),
            measured_rounds=measured["rounds"],
            tok_s=base_tok_s,
        ),
        main=dict(n=MAIN_N, limit=MAIN_LIMIT),
        settings=settings,
        step_ms=step_ms,
        bootstrap_resamples=BOOTSTRAP_RESAMPLES,
        bootstrap_seed=BOOTSTRAP_SEED,
    )


def _show(summary):
    measured = summary["measured"]
    acc = measured["acceptance"]
    print(
        f"Measured DSpark: {measured['tok_s']:.2f} tok/s, "
        f"acceptance {acc:.1%}" if acc is not None else
        f"Measured DSpark: {measured['tok_s']:.2f} tok/s, acceptance -"
    )
    only = summary["dspark_only"]
    print(
        f"limit=0 rounds match {only['matched_problems']}/{summary['problems']}; "
        f"simulated {only['simulated_rounds']} measured {only['measured_rounds']}"
    )
    print(
        f"{'n':>3} {'limit':>5} {'tok/s':>8} {'speedup':>8} {'95% CI':>17} "
        f"{'copy%':>7} {'acc/copy':>8}"
    )
    for row in summary["settings"]:
        lo, hi = row["ci95"]
        mark = " *" if row["n"] == MAIN_N and row["limit"] == MAIN_LIMIT else ""
        print(
            f"{row['n']:3d} {row['limit']:5d} {row['tok_s']:8.2f} {row['speedup']:7.2f}x "
            f"[{lo:5.2f}x, {hi:5.2f}x] {row['copy_round_share']:6.1%} "
            f"{row['tokens_per_copy_round']:8.2f}{mark}"
        )
        if row["n"] == MAIN_N and row["limit"] == MAIN_LIMIT:
            print(
                f"main n={MAIN_N} limit={MAIN_LIMIT}: "
                f"speedup median {row['speedup_median']:.2f}x "
                f"range [{row['speedup_min']:.2f}x, {row['speedup_max']:.2f}x], "
                f"copied-run tokens {row['copied_run_share']:.1%}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Copy probe result folder")
    args = parser.parse_args()
    try:
        summary = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "copy_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    _show(summary)


if __name__ == "__main__":
    main()
