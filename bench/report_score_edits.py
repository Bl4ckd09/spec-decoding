import argparse
import json
from pathlib import Path

from report import RESULTS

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
    if not folders:
        raise ValueError(f"No folders in {path}")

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
    return dict(
        run=folder.name,
        n=len(ids),
        n_reference=n_ref,
        folders=out_folders,
    )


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="edits-score result folder")
    args = parser.parse_args()
    try:
        summary = summarize(args.folder)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "edits_score_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    _show(summary)


if __name__ == "__main__":
    main()
