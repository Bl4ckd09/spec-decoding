import argparse
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent.parent / "results"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
WILSON_Z = 1.959963984540054

_BOXED_RE = re.compile(r"\\boxed\s*\{")
_TEXT_WRAP_RE = re.compile(r"\\(?:text|textbf|textit|mathrm|mathbf|mbox)\s*\{")
_FRAC_RE = re.compile(r"([+-])?\s*\\(?:d|t)?frac\s*\{")
_SLASH_FRAC_RE = re.compile(
    r"(?<!\d)([+-]?\s*(?:\d+(?:,\d{3})+|\d+)(?:\.\d+)?)\s*/\s*([+-]?\s*(?:\d+(?:,\d{3})+|\d+)(?:\.\d+)?)"
)
_NUMBER_RE = re.compile(r"(?<!\d)([+-]?(?:\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+))")


def _extract_braced(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    """Extract balanced {...} content starting at open_brace_idx ('{')."""
    if open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    for i in range(open_brace_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i], i + 1
    return None


def _find_boxed(text: str) -> list[str]:
    boxes = []
    pos = 0
    while True:
        match = _BOXED_RE.search(text, pos)
        if not match:
            break
        extracted = _extract_braced(text, match.end() - 1)
        if extracted is None:
            pos = match.end()
            continue
        content, end = extracted
        boxes.append(content)
        pos = end
    return boxes


def _unwrap_text_commands(s: str) -> str:
    while True:
        match = _TEXT_WRAP_RE.search(s)
        if not match:
            return s
        extracted = _extract_braced(s, match.end() - 1)
        if extracted is None:
            return s
        inner, end = extracted
        s = s[: match.start()] + inner + s[end:]


def _clean_latex(s: str) -> str:
    s = _unwrap_text_commands(s)
    s = s.replace("\\\\$", "").replace("\\$", "")
    s = re.sub(r"\\(?:!|,|;|:| |quad|qquad|left|right)", "", s)
    s = s.replace("$", "").replace("%", "")
    return s.strip()


def _to_decimal(token: str) -> Decimal | None:
    cleaned = token.replace(",", "").replace(" ", "").strip()
    if not cleaned:
        return None
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return value


def _parse_frac(s: str) -> Decimal | None:
    match = _FRAC_RE.search(s)
    if not match:
        return None
    sign = -1 if match.group(1) == "-" else 1
    first = _extract_braced(s, match.end() - 1)
    if first is None:
        return None
    num_str, pos = first
    while pos < len(s) and s[pos].isspace():
        pos += 1
    second = _extract_braced(s, pos)
    if second is None:
        return None
    den_str, _ = second
    num = parse_number(num_str)
    den = parse_number(den_str)
    if num is None or den is None or den == 0:
        return None
    try:
        return Decimal(sign) * (num / den)
    except (InvalidOperation, ZeroDivisionError):
        return None


def parse_number(raw: str) -> Decimal | None:
    """Parse a boxed or gold answer string into a Decimal, or None if unparseable."""
    if not isinstance(raw, str):
        return None
    s = _clean_latex(raw)
    if not s:
        return None
    if "=" in s:
        s = s.rsplit("=", 1)[-1].strip()

    frac_val = _parse_frac(s)
    if frac_val is not None:
        return frac_val

    slash_matches = list(_SLASH_FRAC_RE.finditer(s))
    if slash_matches:
        m = slash_matches[-1]
        num = _to_decimal(m.group(1))
        den = _to_decimal(m.group(2))
        if num is not None and den is not None and den != 0:
            try:
                return num / den
            except (InvalidOperation, ZeroDivisionError):
                return None

    direct = _to_decimal(s)
    if direct is not None:
        return direct

    matches = list(_NUMBER_RE.finditer(s))
    if not matches:
        return None
    return _to_decimal(matches[-1].group(1))


def extract_answer(text: str) -> Decimal | None:
    """Extract the final numeric answer from model output text."""
    if not isinstance(text, str) or not text:
        return None
    boxes = _find_boxed(text)
    if boxes:
        return parse_number(boxes[-1])

    s = _clean_latex(text)
    matches = list(_NUMBER_RE.finditer(s))
    if not matches:
        return None
    return _to_decimal(matches[-1].group(1))


def extract_gold(answer_text: str) -> Decimal:
    """Extract the gold numeric answer following '####' in GSM8K."""
    if "####" not in answer_text:
        raise ValueError(f"Missing '####' in gold answer: {answer_text!r}")
    tail = answer_text.rsplit("####", 1)[-1].strip()
    value = parse_number(tail)
    if value is None:
        raise ValueError(f"Could not parse gold answer: {tail!r}")
    return value


def wilson_ci(correct: int, total: int, z: float = WILSON_Z) -> list[float]:
    if total <= 0:
        raise ValueError("total must be positive")
    p = correct / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def mcnemar_exact_pvalue(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar p-value using math.comb."""
    if only_a < 0 or only_b < 0:
        raise ValueError("Discordant counts must be non-negative")
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    num = 2 * tail
    if num >= (1 << n):
        return 1.0
    shift = max(0, num.bit_length() - 1000)
    return math.ldexp(num >> shift, shift - n)


def paired_bootstrap_diff_ci(
    correct_bf16: np.ndarray,
    correct_int4: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> list[float]:
    """95% paired bootstrap CI for (4-bit minus bf16) accuracy difference in percentage points."""
    diffs = correct_int4.astype(np.float64) - correct_bf16.astype(np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n), dtype=np.int32)
    boot = diffs[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [float(lo), float(hi)]


def _load_folder(folder: Path) -> dict[str, dict[int, dict]]:
    folder = Path(folder)
    files = sorted(folder.glob("*.json"))
    files = [f for f in files if f.name != "quality_summary.json"]
    if not files:
        raise ValueError(f"No result files found in {folder}")

    by_precision: dict[str, dict[int, dict]] = {}
    for file in files:
        rows = json.loads(file.read_text())
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Empty or invalid rows in {file}")
        precision = rows[0]["precision"]
        if precision in by_precision:
            raise ValueError(f"Duplicate precision {precision!r} in {folder}")
        indexed: dict[int, dict] = {}
        for row in rows:
            if row["precision"] != precision:
                raise ValueError(f"Mixed precisions in {file}")
            idx = int(row["index"])
            if idx in indexed:
                raise ValueError(f"Duplicate question index {idx} in {file}")
            indexed[idx] = row
        by_precision[precision] = indexed
    return by_precision


def _rescore_rows(indexed_rows: dict[int, dict], indices: list[int]) -> tuple[dict, np.ndarray]:
    n = len(indices)
    correct_flags = np.zeros(n, dtype=np.int8)
    truncated = 0
    unparsed = 0
    total_tokens = 0

    for pos, idx in enumerate(indices):
        row = indexed_rows[idx]
        gold = parse_number(str(row["gold"]))
        if gold is None:
            raise ValueError(f"Invalid gold value for index {idx}: {row['gold']!r}")
        pred = extract_answer(row["text"])
        if pred is None:
            unparsed += 1
        elif pred == gold:
            correct_flags[pos] = 1
        if row.get("truncated"):
            truncated += 1
        total_tokens += int(row["generated_tokens"])

    n_correct = int(correct_flags.sum())
    acc = n_correct / n
    summary = {
        "n": n,
        "correct": n_correct,
        "accuracy": acc,
        "wilson_ci95": wilson_ci(n_correct, n),
        "truncated": truncated,
        "unparsed": unparsed,
        "mean_tokens": total_tokens / n,
    }
    return summary, correct_flags


def summarize(
    folder: Path,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    folder = Path(folder)
    by_precision = _load_folder(folder)
    if len(by_precision) != 2:
        raise ValueError(f"Expected 2 precisions in {folder}, got {sorted(by_precision)}")
    if "bf16" not in by_precision:
        raise ValueError(f"Expected 'bf16' in {folder}, got {sorted(by_precision)}")

    other_precision = next(p for p in sorted(by_precision) if p != "bf16")
    bf16_rows = by_precision["bf16"]
    other_rows = by_precision[other_precision]

    bf16_keys = set(bf16_rows)
    other_keys = set(other_rows)
    if bf16_keys != other_keys:
        missing = sorted(bf16_keys - other_keys)
        extra = sorted(other_keys - bf16_keys)
        raise ValueError(
            f"Question sets differ between bf16 and {other_precision} "
            f"(only_bf16={missing[:10]}, only_{other_precision}={extra[:10]})"
        )

    indices = sorted(bf16_keys)
    for idx in indices:
        g1 = parse_number(str(bf16_rows[idx]["gold"]))
        g2 = parse_number(str(other_rows[idx]["gold"]))
        if g1 != g2:
            raise ValueError(f"Gold mismatch at index {idx}: {g1} vs {g2}")

    bf16_stats, bf16_ok = _rescore_rows(bf16_rows, indices)
    other_stats, other_ok = _rescore_rows(other_rows, indices)

    both_right = int(np.sum((bf16_ok == 1) & (other_ok == 1)))
    only_bf16_right = int(np.sum((bf16_ok == 1) & (other_ok == 0)))
    only_other_right = int(np.sum((bf16_ok == 0) & (other_ok == 1)))
    both_wrong = int(np.sum((bf16_ok == 0) & (other_ok == 0)))

    diff_points = (other_stats["accuracy"] - bf16_stats["accuracy"]) * 100.0
    diff_ci95 = paired_bootstrap_diff_ci(
        bf16_ok, other_ok, n_resamples=n_resamples, seed=seed
    )
    p_value = mcnemar_exact_pvalue(only_bf16_right, only_other_right)

    return {
        "run": folder.name,
        "n_questions": len(indices),
        "precisions": {
            "bf16": bf16_stats,
            other_precision: other_stats,
        },
        "paired": {
            "baseline": "bf16",
            "candidate": other_precision,
            "both_right": both_right,
            "only_bf16_right": only_bf16_right,
            "only_4bit_right": only_other_right,
            "both_wrong": both_wrong,
            "diff_points": diff_points,
            "diff_ci95_points": diff_ci95,
            "bootstrap_resamples": n_resamples,
            "bootstrap_seed": seed,
            "mcnemar_exact_p": p_value,
        },
    }


def _show(summary: dict) -> None:
    print(f"Run: {summary['run']} | questions={summary['n_questions']}")
    print(f"{'Precision':<14} {'Acc':>7} {'95% Wilson CI':>19} {'Trunc':>6} {'Unp':>5} {'MeanTok':>8}")
    for precision, stats in summary["precisions"].items():
        lo, hi = stats["wilson_ci95"]
        print(
            f"{precision:<14} {stats['accuracy'] * 100:6.2f}% "
            f"[{lo * 100:5.2f}%, {hi * 100:5.2f}%] "
            f"{stats['truncated']:6d} {stats['unparsed']:5d} {stats['mean_tokens']:8.1f}"
        )
    p = summary["paired"]
    lo, hi = p["diff_ci95_points"]
    print()
    print(
        f"Paired ({p['candidate']} - {p['baseline']}): "
        f"{p['diff_points']:+.2f} pts [{lo:+.2f}, {hi:+.2f}] | "
        f"McNemar exact p={p['mcnemar_exact_p']:.4g}"
    )
    print(
        f"Contingency: both_right={p['both_right']} only_bf16={p['only_bf16_right']} "
        f"only_4bit={p['only_4bit_right']} both_wrong={p['both_wrong']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Quality evaluation result folder")
    args = parser.parse_args()
    try:
        summary = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "quality_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    _show(summary)


if __name__ == "__main__":
    main()
