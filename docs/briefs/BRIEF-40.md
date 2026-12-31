# Brief 40: read more prompts at a time

With 64 requests on the H100 and 3 guesses, reading prompts takes a third of the time. The decoder may read 4 prompts together, but 768 prompts took 380 reads, because few slots are free at once. Let it read bigger groups and let it wait until several slots are free.

Files: `batch.py`, `bench/modal_batch.py`, `bench/modal_probe_attention.py`, new `bench/report_prefill_groups.py`, `tests/test_batch.py`, new `tests/test_prefill_groups.py`. Nothing else. Do not commit. Do not start any Modal run.

1. `PREFILL_ROWS = (1, 4, 8, 16)`. `generate_batch(..., prefill_rows=4, refill_at=1)`, both only valid with `batch_prefill=True` when they differ from the defaults. `prefill_rows` is one of `PREFILL_ROWS`. `refill_at` is an integer from 1 to the number of slots. Anything else raises `ValueError` before any work. Both together with `arrivals` or `sizes` raise `ValueError` when they differ from the defaults, because waiting would delay requests there and nobody tested it.
2. A group holds at most `prefill_rows` prompts. The compiled path pads it to the smallest entry of `PREFILL_ROWS` that fits. With the defaults every group, padding and call is exactly as now.
3. After a round, new prompts are read only if the number of free slots is at least `min(refill_at, len(queue))`, or if no slot is active. The first fill at the start is never delayed. The run must always end and every request must be answered once. A group in which every request ends at its first token must not leave the loop stuck.
4. Record in the stats, only with `batch_prefill`: `prefill_rows` and `refill_at`. Rounds with empty slots are already visible from `rounds` and `row_rounds`.
5. `load_and_warm_batch(..., prefill_rows=4)` warms only the entries of `PREFILL_ROWS` up to that number, so every current caller warms what it does today.
6. `modal_probe_attention.py`: a function `prefill_groups(run_id, prompts, batch, requests, k, settings)` on the H100 and an entrypoint `groups(sizes="64x768", k=3, settings="4:1,8:1,4:4,8:8,16:16")` with `prefill_rows:refill_at` pairs. The first setting is the base. In one container it runs plain and k guesses for each setting, in order, and then everything again in reverse order. Follow `guesses`: same loading (`grouped=True`, `ks=[k]`), stance, saving after every run, folder `prefillgroups-H100-<stamp>-<id>`, file `p<batch>.json`, download in `finally`. Also time the prompt read itself for 1, 4, 8 and 16 rows with `_measure`, 20 repeats, median, target and draft together. For each setting count how many answers differ from the base setting of the same kind and give the largest logit gap with `_compare_outputs`. That replay runs one sequence at a time, so replay each different pair only once and reuse the result for repeated prompts.
7. `report_prefill_groups.py <folder> [--out NAME]`: for each kind and setting the total tok/s (mean of the two runs, and both), the ratio to the base of the same kind, prompt reads, prompts per read, prefill seconds, decode seconds, mean active slots per round, answers that differ and the largest gap. Reuse the checks in `report_batch.py`. A missing run fails with a clear message.
8. Tests with the tiny models that `tests/test_batch.py` already uses: every setting in point 6 gives the same answers as the default for plain and speculation, with a queue longer than the slots, prompts of different lengths and an EOS that ends some requests at their first token. `refill_at` lowers the number of reads. The defaults give the same groups as before. Wrong values raise. Entry point settings that are not valid raise before any Modal call. The report on a small made-up record.

Keep it small and follow the style around it.

## Done when

- `uv run pytest -q tests/test_batch.py tests/test_prefill_groups.py` exits 0.
- `uv run python -c "import sys; sys.path.insert(0,'bench'); import modal_probe_attention, report_prefill_groups"` exits 0.
- `git status --short` shows only the files named above and this brief.
- Break test: ignore `refill_at` in the scheduler, see a test fail, then undo it.

Do not stop to ask for approval. Deliver the finished file.
