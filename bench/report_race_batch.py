import argparse
import json
from pathlib import Path

from report import RESULTS


def _speed(runs):
    speeds = [run["tokens"] / run["total_seconds"] for run in runs]
    return dict(tok_s=sum(speeds) / len(speeds), tok_s_runs=speeds, tokens=runs[0]["tokens"])


def summarize(folder):
    rows = []
    for path in sorted(Path(folder).glob("b*.json"), key=lambda item: int(item.stem[1:])):
        ours = json.loads(path.read_text())
        slots, racers, outputs = ours["batch"], {}, {}
        for kind, name in (("plain", "plain"), ("spec", "dspark")):
            runs = [run for run in ours["runs"] if run["kind"] == kind]
            outputs[f"ours-{name}"] = runs[0]["outputs"]
            racers[f"ours-{name}"] = _speed([dict(
                total_seconds=run["stats"]["total_seconds"],
                tokens=sum(map(len, run["outputs"]))) for run in runs])
        for name in ("plain", "dspark"):
            other = Path(folder) / f"vllm-{name}-{slots}.json"
            if not other.is_file():
                continue
            theirs = json.loads(other.read_text())
            if (theirs["gpu_name"], theirs["requests"], theirs["slots"]) != (
                    ours["gpu_name"], ours["n_prompts"], slots):
                raise ValueError(f"{other.name} ran on another GPU or queue")
            racers[f"vllm-{name}"] = _speed(theirs["runs"])
            outputs[f"vllm-{name}"] = theirs["runs"][0]["outputs"]
        for name, racer in racers.items():
            racer["differ_from_ours_plain"] = sum(
                a != b for a, b in zip(outputs[name], outputs["ours-plain"]))
        rows.append(dict(slots=slots, requests=ours["n_prompts"], gpu_name=ours["gpu_name"],
                         racers=racers))
    if not rows:
        raise ValueError(f"No results in {folder}")
    return rows


def summarize_edits(folder):
    """vLLM setups on code edits, each against plain decoding at the same number of slots."""
    rows = []
    for path in sorted(Path(folder).glob("vllm-plain-*.json"),
                       key=lambda item: int(item.stem.split("-")[-1])):
        plain = json.loads(path.read_text())
        slots, racers = plain["slots"], {}
        for other in sorted(Path(folder).glob(f"vllm-*-{slots}.json")):
            data = json.loads(other.read_text())
            if (data["gpu_name"], data["requests"]) != (plain["gpu_name"], plain["requests"]):
                raise ValueError(f"{other.name} ran on another GPU or queue")
            racer = _speed(data["runs"])
            racer["differ_from_plain"] = sum(a != b for a, b in zip(
                data["runs"][0]["outputs"], plain["runs"][0]["outputs"]))
            racers[other.stem.split("-")[1]] = racer
        for racer in racers.values():
            racer["speedup"] = racer["tok_s"] / racers["plain"]["tok_s"]
        rows.append(dict(slots=slots, requests=plain["requests"], gpu_name=plain["gpu_name"],
                         racers=racers))
    if not rows:
        raise ValueError(f"No results in {folder}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--edits", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.edits:
        rows = summarize_edits(args.folder)
        (RESULTS / (args.out or "race_edits_summary.json")).write_text(json.dumps(rows, indent=2) + "\n")
        for row in rows:
            print(f"{row['slots']} slots, {row['requests']} requests, {row['gpu_name']}")
            for name, racer in row["racers"].items():
                runs = " ".join(f"{speed:.0f}" for speed in racer["tok_s_runs"])
                print(f"  {name:8} {racer['tok_s']:7.0f} tok/s ({runs})  {racer['speedup']:.2f}x  "
                      f"tokens {racer['tokens']}  differ {racer['differ_from_plain']}")
        return
    rows = summarize(args.folder)
    (RESULTS / (args.out or "race_batch_summary.json")).write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(f"{row['slots']} slots, {row['requests']} requests, {row['gpu_name']}")
        for name, racer in row["racers"].items():
            runs = " ".join(f"{speed:.0f}" for speed in racer["tok_s_runs"])
            print(f"  {name:12} {racer['tok_s']:7.0f} tok/s ({runs})  tokens {racer['tokens']}  "
                  f"differ from ours plain {racer['differ_from_ours_plain']}")


if __name__ == "__main__":
    main()
