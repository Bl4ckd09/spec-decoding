"""Check request alignment before comparing fixed and compacted batches."""

from math import isclose, isfinite

SEEDS = (0, 1)
RUNS = ((0, "plain"), (0, "spec"), (1, "spec"), (1, "plain"))
SIZE_RUNS = ((0, "plain"), (0, "plain-small"), (0, "spec"), (0, "spec-small"),
             (1, "spec-small"), (1, "spec"), (1, "plain-small"), (1, "plain"))


def check_rate(rate):
    if type(rate) not in (int, float) or not isfinite(rate) or rate <= 0:
        raise ValueError("Arrival rates must be positive and finite")


def _check_compaction(stats, slots):
    fields = ("rounds", "row_rounds", "slot_rounds", "moves")
    if any(type(stats.get(key)) is not int for key in fields):
        raise ValueError("Missing or invalid compaction counters")
    rounds, active, allocated, moves = (stats[key] for key in fields)
    if not (0 < rounds <= active <= allocated <= slots * rounds and 0 <= moves <= active):
        raise ValueError("Inconsistent compaction counters")


def _seconds(value, field):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"Invalid {field} in arrival trace")
    return value


def _check_timing(stats, arrivals):
    total = _seconds(stats.get("total_seconds"), "total_seconds")
    prefill = _seconds(stats.get("prefill_seconds"), "prefill_seconds")
    idle = _seconds(stats.get("idle_seconds", 0), "idle_seconds")
    if total == 0 or prefill + idle > total:
        raise ValueError("Invalid total, prefill or idle duration")
    if "decode_seconds" in stats:
        decode = _seconds(stats["decode_seconds"], "decode_seconds")
        if not isclose(prefill + idle + decode, total, abs_tol=1e-9):
            raise ValueError("Run durations disagree with total time")

    prev_arrival = prev_start = prev_first = 0
    for index, (row, stamp) in enumerate(zip(stats["prompts"], arrivals, strict=True)):
        arrival = _seconds(row.get("arrival_seconds"), "arrival_seconds")
        _seconds(stamp, "arrival")
        start = _seconds(row.get("start_seconds"), "start_seconds")
        first = _seconds(row.get("first_token_seconds"), "first_token_seconds")
        finish = _seconds(row.get("finish_seconds"), "finish_seconds")
        gap = _seconds(row.get("max_gap_seconds"), "max_gap_seconds")
        if not arrival <= start <= first <= finish <= total or finish == arrival:
            raise ValueError(f"Impossible timeline for request {index}")
        # Admission and prefill are FIFO. Short answers can finish out of order.
        if arrival < prev_arrival or start < prev_start or first < prev_first:
            raise ValueError(f"Out-of-order admission or prefill for request {index}")
        if gap > finish - first or (row["tokens"] == 1 and gap != 0):
            raise ValueError(f"Impossible token gap for request {index}")
        prev_arrival, prev_start, prev_first = arrival, start, first


def validated_runs(record, prompt_count=None):
    check_rate(record.get("rate"))
    runs = record["runs"]
    expected = SIZE_RUNS if record.get("sizes") else RUNS
    if [(run["seed"], run["kind"]) for run in runs] != list(expected):
        raise ValueError(f"rate {record['rate']} is missing a run")
    n = record.get("n")
    if type(n) is not int or n <= 0:
        raise ValueError("Invalid request count")
    references = {run["seed"]: run for run in runs if run["kind"] == "plain"}
    for run in runs:
        check_rate(run.get("rate"))
        if run["rate"] != record["rate"]:
            raise ValueError("Run rate differs from the arrival report")
        seed = run["seed"]
        reference = references[seed]
        stats = run["stats"]
        prompts = stats["prompts"]
        indices, outputs = run.get("prompt_indices"), run.get("outputs")
        if any(not isinstance(rows, list) or len(rows) != n for rows in (indices, outputs, prompts)):
            raise ValueError("Request count differs from prompt indices, outputs or statistics")
        if indices != reference["prompt_indices"] or any(type(i) is not int or i < 0 for i in indices):
            raise ValueError(f"seed {seed} has different or invalid prompt indices")
        if prompt_count is not None and any(i >= prompt_count for i in indices):
            raise ValueError("Prompt index exceeds the replay corpus")
        times = [row["arrival_seconds"] for row in prompts]
        if times != run.get("arrivals") or times != reference.get("arrivals"):
            raise ValueError(f"rate {record['rate']} seed {seed} has different arrivals")
        for tokens, row in zip(outputs, prompts, strict=True):
            if (not isinstance(tokens, list) or not tokens or type(row.get("tokens")) is not int
                    or len(tokens) != row["tokens"] or any(type(t) is not int or t < 0 for t in tokens)):
                raise ValueError("Invalid output tokens or token count")
        _check_timing(stats, run["arrivals"])
        if run["kind"].endswith("-small"):
            _check_compaction(stats, record["slots"])
    return runs
