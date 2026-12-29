"""Where the time of one plain decode step goes, in vLLM and in ours."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

# Defined here so that vLLM's worker can import this one file.
RESULTS = Path(__file__).resolve().parent.parent / "results"
PARTS = ("vllm", "ours-compiled", "ours-eager")
SHORT, LONG, REPEATS = 64, 128, 3
STEPS, DELAY = 20, 64
STEP_MARK = "decode_step"
GPU_EVENTS = ("kernel", "gpu_memcpy", "gpu_memset")
# First match wins: "scaled_dot" holds "dot" and fused softmax kernels hold "copy".
# cuBLAS names its H100 matmuls "nvjet_..." and "cublasLt::splitKreduce_kernel".
GROUPS = {
    "attention": ("flash", "scaled_dot", "sdpa"),
    "matmul": ("gemm", "gemv", "dot", "nvjet", "cublas"),
    "softmax": ("softmax",),
    "copy": ("memcpy", "memset", "copy", "scatter", "index", "gather"),
}


def step_ms(short, long):
    """Milliseconds per step from the seconds of runs with 64 and with 128 new tokens."""
    return (median(long) - median(short)) / (LONG - SHORT) * 1000


def time_steps(run):
    """`run(new_tokens)` returns the seconds of one whole batch."""
    run(SHORT)
    seconds = {str(SHORT): [], str(LONG): []}
    for _ in range(REPEATS):
        for count in (SHORT, LONG):
            seconds[str(count)].append(run(count))
    return dict(seconds=seconds, step_ms=step_ms(seconds[str(SHORT)], seconds[str(LONG)]))


def _group(name):
    name = name.lower()
    return next((group for group, words in GROUPS.items() if any(w in name for w in words)), "other")


def step_marks(events):
    """One annotation per step: ours, or the one vLLM's worker writes."""
    return [event["name"] for event in events
            if event.get("ph") == "X" and event.get("cat") == "user_annotation"
            and (event["name"] == STEP_MARK or event["name"].startswith("execute_context_"))]


def analyse(events, steps):
    events = [event for event in events if event.get("ph") == "X"]
    gpu = sorted((event for event in events if event.get("cat") in GPU_EVENTS),
                 key=lambda event: event["ts"])
    if not gpu:
        raise ValueError("No GPU events in the trace")
    cpu_ops = {event["args"]["External id"]: event["name"] for event in events
               if event.get("cat") == "cpu_op" and "External id" in event.get("args", {})}

    def per_step(us):
        return us / steps / 1000

    groups = dict.fromkeys(("matmul", "attention", "softmax", "copy", "other"), 0.0)
    time, calls, ops = Counter(), Counter(), Counter()
    first = last = gpu[0]["ts"]
    busy = 0.0
    for event in gpu:
        start, dur, name = event["ts"], event["dur"], event["name"]
        busy += max(0.0, start + dur - max(start, last))
        last = max(last, start + dur)
        groups[_group(name)] += dur
        time[name[:160]] += dur
        calls[name[:160]] += 1
        op = cpu_ops.get(event.get("args", {}).get("External id"))
        if op is not None:
            ops[op] += dur

    result = dict(
        steps=steps, span_ms=per_step(last - first), busy_ms=per_step(busy),
        idle_ms=per_step(last - first - busy), kernels=len(gpu) / steps,
        groups={group: per_step(us) for group, us in groups.items()},
        top=[dict(name=name, ms=per_step(us), calls=calls[name] / steps)
             for name, us in time.most_common(25)])
    if ops:
        result["ops"] = {op: per_step(us) for op, us in ops.most_common()}
    found = len(step_marks(events))
    if found and found != steps:
        result["warning"] = f"trace holds {found} steps, expected {steps}"
    return result


def summarize(folder):
    parts = {}
    for name in PARTS:
        path = Path(folder) / f"{name}.json"
        parts[name] = json.loads(path.read_text()) if path.is_file() else None
    if not any(parts.values()):
        raise ValueError(f"No results in {folder}")
    return parts


def _print(parts):
    def row(label, pick):
        cells = []
        for part in parts.values():
            value = None if part is None else pick(part)
            cells.append(f"{'-' if value is None else f'{value:.3f}':>15}")
        print(f"{label:16}" + "".join(cells))

    print(f"{'per step':16}" + "".join(f"{name:>15}" for name in parts))
    row("unprofiled ms", lambda part: part.get("step_ms"))
    for key in ("span_ms", "busy_ms", "idle_ms", "kernels"):
        row(key, lambda part: part.get("profile", {}).get(key))
    for group in ("matmul", "attention", "softmax", "copy", "other"):
        row(f"{group} ms", lambda part: part.get("profile", {}).get("groups", {}).get(group))
    for name, part in parts.items():
        if part is None:
            print(f"\n{name}: missing")
            continue
        profile = part.get("profile", {})
        print(f"\n{name}: top kernels (ms, calls per step)")
        for note in (part.get("error"), profile.get("warning")):
            if note:
                print(f"  ! {note}")
        for kernel in profile.get("top", [])[:12]:
            print(f"  {kernel['ms']:8.3f} {kernel['calls']:8.1f}  {kernel['name']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", default="profile_gap_summary.json")
    args = parser.parse_args()
    parts = summarize(args.folder)
    (RESULTS / args.out).write_text(json.dumps(parts, indent=2) + "\n")
    _print(parts)


if __name__ == "__main__":
    main()
