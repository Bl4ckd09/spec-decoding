# Brief 17: requests that arrive over time

All batched results so far start with a full queue. Measure what a user would wait for when requests arrive at random times: bf16, 16 slots, batched plain decoding against DSpark, at three arrival rates. Plain decoding can finish about 0.9 requests per second at 16 slots and DSpark about 1.9, so the rates are 0.4 (light), 0.8 (near the limit of plain) and 1.6 (above it).

## Files
1. `batch.py`, `generate_batch(..., arrivals=None)`
   - `arrivals`: one time in seconds since the start per prompt, nonnegative and not decreasing. Bad values or a wrong length raise ValueError before the start. `None` keeps today's behaviour, outputs and stats keys, all requests at time 0.
   - A prompt can only take a slot once it has arrived. First come, first served. After every round, free slots take arrived prompts. If no slot is active, sleep until the next arrival. No busy loop, and no GPU round without an active row.
   - Add to each entry of `stats["prompts"]`: `arrival_seconds`, `start_seconds` (when its prefill starts), `first_token_seconds` (when the first token is on the CPU), and `max_gap_seconds` (the longest time between two moments when the request got tokens, 0 if there was only one). `finish_seconds` stays the time since the start.
   - Add `idle_seconds` (time slept). `decode_seconds` = total minus prefill minus idle.
2. `bench/modal_arrivals.py`, app `spec-decoding-arrivals`
   - Reuse the load, warmup and checks of `bench/modal_batch.py`. Move that part of `_run_batch` into a helper there and call it from both places, without changing the batch measurement.
   - `make_arrivals(n, rate, seed)`: Poisson arrivals from `random.Random(seed)`, first one at time 0.
   - `make_requests(prompts, n, seed)`: n requests that cycle through the 48 prompts, shuffled within each cycle with the seed.
   - One GPU call per rate with `starmap`, L4, `max_containers=3`, `timeout=3600`, `retries=0`, `single_use_containers=True`. In each: runs in the order plain seed 0, spec seed 0, spec seed 1, plain seed 1. Both kinds use the same requests and arrival times for a seed. 96 requests, 128 new tokens. Fail if a graph is recorded again. Save after each run.
   - Entrypoint `main(rates="0.4,0.8,1.6", n=96)`, validated before any remote call. Results in `results/arrivals-<stamp>-<id>/r<rate>.json` with rate, seed, kind, request prompt indices, token ids and stats.
3. `bench/report_arrivals.py <folder>`, no torch. Per rate and kind, over the requests of both seeds: median and 95th percentile of the time to the first token and of the time to the full answer, both counted from the arrival, median and 95th percentile of `max_gap_seconds`, mean wait for a slot (start minus arrival), output tok/s (tokens / total_seconds), mean active rows, share of total time spent on prefill, and the median full-answer time for each seed on its own. Print it and save `results/arrivals_summary.json`. Raise if a run is missing or the arrival times differ between kinds for a seed.
4. Tests, no Modal calls: in `tests/test_batch.py`, with arrivals the outputs still equal `generate_plain`, with and without a draft, on 1 and 3 slots, including a gap that empties all slots. Time order holds for each request (arrival <= start <= first token <= finish), no request starts before it arrives, starts are first come first served, and bad arrivals raise. Patch the clock and sleep, or use arrivals of a few hundredths of a second, so the tests stay fast. `tests/test_report_arrivals.py`: hand-checked numbers, a missing run and different arrivals raise. Test `make_arrivals` and `make_requests` (fixed for a seed, first at 0, not decreasing, each prompt used twice for n=96).

## Constraints
- Smallest diff that works. No new dependency. Do not touch the other decoder modules, README.md or results/.
- `batch.py` must work with Transformers 4.51.3 (local) and 4.57.6 (container).
- Imports stay flat. Every local module that a container imports, also through another module at the top level, must be in that image, for the CPU image too. No build step after `add_local_*`.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_batch.py tests/test_report_batch.py tests/test_report_arrivals.py`
2. `uv run --isolated --with "transformers==4.57.6" pytest -q tests/test_batch.py`
3. `uv run python -m py_compile *.py bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_arrivals, modal_batch, report_arrivals"`

## Break test
Let a prompt take a slot before it has arrived. The arrival test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
