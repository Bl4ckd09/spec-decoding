# Brief 34: fewer guesses in the batched decoder

`batch.py` always proposes and checks 7 tokens per round. In vLLM, 3 guesses beat 7 by 34% with 128 requests. Let our batched decoder use k = 1 to 7 guesses, and benchmark k = 2, 3, 4 and 7 on H100s.

Files you may change: `batch.py`, `bench/modal_batch.py`, `bench/modal_probe_attention.py`, `tests/test_batch.py`. You may add `bench/report_guesses.py` and `tests/test_report_guesses.py`. No other files. Do not commit. Do not start any Modal run. Read these files first, and also `dspark.py` and `dflash.py`.

## batch.py

1. `generate_batch(..., k=BLOCK_SIZE)`. Reject a `k` that is not an int (bool is not allowed) in 1..BLOCK_SIZE with a ValueError. It only matters with a draft.
2. With a draft, a round checks k + 1 tokens per row. `features` is allocated with k + 1 positions, so that `features[:size]` stays contiguous. `offsets`, `target_width`, the `packed` indices and `stats["drafted"]` use k. The prompt length check keeps using `VERIFY_BLOCK_SIZE`.
3. `BatchDraft._propose` takes k from the features it gets: `k = features.shape[1] - 1`. Its context positions use the first k + 1 offsets. The draft block stays 7 tokens wide through all layers, so the first k proposals are the same as with k = 7. Only the first k hidden positions go through `norm`, `lm_head` and the Markov head. It returns k tokens per row.
4. `BatchTarget(..., checks=1)`: the number of different check widths that will be compiled. The compile limit becomes `max(current, (1 + checks) * sizes + 2)`. With `checks=1` this equals the present value. Different widths then get their own compiled graphs through their input shapes. Do not add other compile wrappers.
5. With k = 7 the behaviour is unchanged.

## bench

6. `load_and_warm_batch(..., ks=(BLOCK_SIZE,))`: pass `checks=len(ks)` and warm the check and the draft step for every k, with inputs of k + 1 positions. `run_check(rows=batch, k=...)` and `run_draft(rows=batch, k=...)` default to the largest k in `ks`. Existing callers must work unchanged.
7. In `modal_probe_attention.py` add a function `guesses(run_id, prompts, batch, requests, ks)` with the same options as `long_queue`, and a local entrypoint `fewer(sizes="64x768,128x1536", ks="2,3,4,7")`, one container per size with `starmap`. It loads with bf16, `warm_prefill=True`, `grouped=True`. It measures the median step time of plain and of check and draft for every k (like `_run_batch` does, under `fail_on_recompile`). Then it runs `generate_batch` with `batch_prefill=True` in this order: plain, every k in the given order, every k in reverse order, plain. After each run call `sync()` and `check_graphs()`, append `dict(kind, k, outputs, stats)` (k is None for plain) and save. At the end store for every k `n_differ` and `max_logit_gap` against the first plain run with `_compare_outputs`, whether its two runs gave the same outputs, and the peak memory. File: `g{batch}.json`, with `batch`, `requests`, `gpu_name`, `cache_capacity`, `step_ms`, `runs`, `compare`. Run folder prefix `guesses-H100`. Download and compact the JSON like `queue` does.
8. `bench/report_guesses.py <folder> [--price 4.29] [--out guesses_summary.json]`: for every `g*.json`, one row for plain and one for each k: total tok/s (mean of the two runs, and both runs), speedup against plain, tokens per row and round (tokens made in decode rounds divided by `row_rounds`), n_differ, max gap, cost per 1M tokens. Print a table and write the summary to `RESULTS`. Put the maths in a function that a test can call.

## Tests

9. In `tests/test_batch.py`, with the tiny models: for k in 1, 3, 7, with `sizes` None and (1, 2, 4), and `batch_prefill` False and True, the output equals plain decoding and `stats["drafted"] == k * stats["row_rounds"]`. The first k proposals of `propose` with k + 1 feature positions equal those with 8, when the counts are at most k + 1. Bad k values raise. The compile limit fits every size and width.
10. In `tests/test_report_guesses.py`, a check of the report maths with numbers worked out by hand.

Keep the diff small and match the style of the code. No new dependencies.

## Done when

- `uv run pytest -q tests/test_batch.py tests/test_report_guesses.py tests/test_grouped.py` exits 0.
- `uv run --isolated --with "transformers==4.57.6" pytest -q tests/test_batch.py` exits 0.
- `git diff --stat` and `git status --short` show only the files named above.
- Break test: let `_propose` use a draft block of k tokens or wrong context offsets, see a new test fail, then put it back.

Do not stop to ask for approval. Deliver the finished file.
