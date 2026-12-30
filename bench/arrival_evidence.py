"""Check request alignment before comparing fixed and compacted batches."""

SEEDS = (0, 1)
RUNS = ((0, "plain"), (0, "spec"), (1, "spec"), (1, "plain"))
SIZE_RUNS = ((0, "plain"), (0, "plain-small"), (0, "spec"), (0, "spec-small"),
             (1, "spec-small"), (1, "spec"), (1, "plain-small"), (1, "plain"))


def _check_compaction(stats, slots):
    fields = ("rounds", "row_rounds", "slot_rounds", "moves")
    if any(type(stats.get(key)) is not int for key in fields):
        raise ValueError("Missing or invalid compaction counters")
    rounds, active, allocated, moves = (stats[key] for key in fields)
    if not (0 < rounds <= active <= allocated <= slots * rounds and 0 <= moves <= active):
        raise ValueError("Inconsistent compaction counters")


def validated_runs(record, prompt_count=None):
    runs = record["runs"]
    expected = SIZE_RUNS if record.get("sizes") else RUNS
    if [(run["seed"], run["kind"]) for run in runs] != list(expected):
        raise ValueError(f"rate {record['rate']} is missing a run")
    n = record.get("n")
    if type(n) is not int or n <= 0:
        raise ValueError("Invalid request count")
    references = {run["seed"]: run for run in runs if run["kind"] == "plain"}
    for run in runs:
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
        if run["kind"].endswith("-small"):
            _check_compaction(stats, record["slots"])
    return runs
