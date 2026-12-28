import argparse
import json
from pathlib import Path

from report import RESULTS
from report_quality import mcnemar_exact_pvalue, wilson_ci

KINDS = ("plain", "dspark", "copy")
PAIRS = (("dspark", "plain"), ("copy", "plain"))


def _passed(status):
    return status == "passed"


def summarize(folder: Path) -> dict:
    folder = Path(folder)
    path = folder / "scores.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}")
    scores = json.loads(path.read_text())
    problems = scores.get("problems") or []
    if not problems:
        raise ValueError(f"No problems in {path}")
    folders = scores.get("folders") or []
    models = scores.get("models") or []
    if not folders and not models:
        raise ValueError(f"No folders or models in {path}")

    ids = [str(row["id"]) for row in problems]
    ref_ok = {str(row["id"]): not row.get("reference_failed") and _passed(row["reference"]["status"])
              for row in problems}
    n_ref = sum(ref_ok.values())
    out_folders = {}
    for name in folders:
        kinds = {}
        by_kind = {kind: {} for kind in KINDS}
        hashes = {kind: {} for kind in KINDS}
        for row in problems:
            pid = str(row["id"])
            runs = (row.get("runs") or {}).get(name)
            if not runs:
                raise ValueError(f"Missing runs for {name} problem {pid}")
            for kind in KINDS:
                if kind not in runs:
                    raise ValueError(f"Missing {kind} for {name} problem {pid}")
                by_kind[kind][pid] = _passed(runs[kind]["status"])
                hashes[kind][pid] = runs[kind]["code_hash"]
        for kind in KINDS:
            passed_all = sum(by_kind[kind][pid] for pid in ids)
            passed_ref = sum(by_kind[kind][pid] for pid in ids if ref_ok[pid])
            kinds[kind] = dict(passed=passed_all, n=len(ids),
                               passed_reference=passed_ref, n_reference=n_ref)
        pairs = {}
        for left, right in PAIRS:
            only_left = [pid for pid in ids if by_kind[left][pid] and not by_kind[right][pid]]
            only_right = [pid for pid in ids if by_kind[right][pid] and not by_kind[left][pid]]
            same_code = sum(hashes[left][pid] == hashes[right][pid] for pid in ids)
            pairs[f"{left}_vs_{right}"] = dict(
                only_left=only_left,
                only_right=only_right,
                n_only_left=len(only_left),
                n_only_right=len(only_right),
                same_code=same_code,
            )
        out_folders[name] = dict(kinds=kinds, pairs=pairs)
    summary = dict(
        run=folder.name,
        n=len(ids),
        n_reference=n_ref,
        folders=out_folders,
    )
    if models:
        # Without a lookup folder, compare with the plain answers among the models.
        first = folders[0] if folders else "plain"
        base = None
        if folders:
            base = {str(row["id"]): row["runs"][first]["plain"] for row in problems}
        elif "plain" in models:
            base = {str(row["id"]): row["models"]["plain"] for row in problems}
        plain = {pid: _passed(cell["status"]) for pid, cell in (base or {}).items()}
        out_models = {}
        for name in models:
            passed_ids = []
            truncated = 0
            by_id = {}
            for row in problems:
                pid = str(row["id"])
                cell = (row.get("models") or {}).get(name)
                if not cell:
                    raise ValueError(f"Missing {name} for problem {pid}")
                ok = _passed(cell["status"])
                by_id[pid] = ok
                if ok:
                    passed_ids.append(pid)
                if cell.get("truncated"):
                    truncated += 1
            passed = len(passed_ids)
            out_models[name] = dict(
                passed=passed,
                n=len(ids),
                wilson_ci95=wilson_ci(passed, len(ids)),
                truncated=truncated,
            )
            if base is None or (not folders and name == "plain"):
                continue
            only_model = [pid for pid in ids if by_id[pid] and not plain[pid]]
            only_plain = [pid for pid in ids if plain[pid] and not by_id[pid]]
            vs_plain = dict(
                folder=first,
                only_model=only_model,
                only_plain=only_plain,
                n_only_model=len(only_model),
                n_only_plain=len(only_plain),
                mcnemar_exact_p=mcnemar_exact_pvalue(len(only_model), len(only_plain)),
            )
            if not folders:
                vs_plain["same_code"] = sum(
                    row["models"][name]["code_hash"] == base[str(row["id"])]["code_hash"]
                    for row in problems
                )
            out_models[name]["vs_plain"] = vs_plain
        summary["models"] = out_models
    return summary


def _show(summary: dict) -> None:
    print(f"Run: {summary['run']}  problems={summary['n']}  reference_passed={summary['n_reference']}")
    for name, entry in summary["folders"].items():
        print()
        print(name)
        for kind, stats in entry["kinds"].items():
            print(
                f"  {kind}: {stats['passed']}/{stats['n']}  "
                f"reference {stats['passed_reference']}/{stats['n_reference']}"
            )
        for label, pair in entry["pairs"].items():
            left, right = label.split("_vs_")
            print(
                f"  {left} vs {right}: only_{left}={pair['n_only_left']} {pair['only_left']}  "
                f"only_{right}={pair['n_only_right']} {pair['only_right']}  "
                f"same_code={pair['same_code']}"
            )
    for name, stats in (summary.get("models") or {}).items():
        lo, hi = stats["wilson_ci95"]
        print()
        print(
            f"{name}: {stats['passed']}/{stats['n']}  "
            f"wilson [{lo:.3f}, {hi:.3f}]  truncated {stats['truncated']}"
        )
        vs = stats.get("vs_plain")
        if not vs:
            continue
        print(
            f"  vs plain {vs['folder']}: only_model={vs['n_only_model']} {vs['only_model']}  "
            f"only_plain={vs['n_only_plain']} {vs['only_plain']}  "
            f"McNemar exact p={vs['mcnemar_exact_p']:.4g}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="edits-score result folder")
    parser.add_argument("--out")
    args = parser.parse_args()
    try:
        summary = summarize(args.folder)
        name = "edits_score_summary.json" if args.out is None else args.out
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
