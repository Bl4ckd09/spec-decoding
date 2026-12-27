# Brief 21: copy drafts from the prompt, for real

The probe (brief 20) estimates 1.62x over DSpark on code edits when a round proposes the 32 tokens that followed an earlier copy of the last 4 or more tokens. Build that decoder and time it. Greedy only, one request at a time.

## Files
1. `dflash.py`, two small additions, no change for existing callers
   - `DFlashTarget.verify(ids, block_size=None)`: `None` means `self.block_size`. The same compiled function is used for both sizes, so each size is its own compiled shape. The capacity check uses the size in use.
   - `DFlashDraft.append(features)`: uncompiled. Writes the context keys and values for `features` (n, F) at slots length..length+n-1 and moves `length`. Raise if it does not fit. `prefill` should share this code.
2. `lookup.py` (new, at the root)
   - `COPY_LIMIT = 32`, `COPY_BLOCK = 33`, `MIN_MATCH = 4`, `MAX_MATCH = 16`.
   - `CopyIndex(tokens)` with `extend(tokens)` and `find(limit)`: same answers as `report_copy.find_copy(tokens, MIN_MATCH, limit)`, but from a dict of MIN_MATCH-grams to their positions, updated as tokens arrive, so a call does not scan the whole text. Longest match up to MAX_MATCH wins, the latest one on a tie, never past the current end.
   - `generate_lookup(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids, *, accepted_per_round=None)`: same signature and return value as `generate_dspark`. Raises on temperature != 0.
     Each round: if `find(min(COPY_LIMIT, max_new - len(tokens) - 1))` returns tokens and COPY_BLOCK fits in the target cache, check them with `target.verify(block, COPY_BLOCK)`, else do a normal DSpark round. The accept rule, the EOS cut, the crop and the features kept are the same as in `_generate`. Compare tokens with the argmax directly.
     Features of rounds the draft has not read are kept. At the next DSpark round all but the last `draft.context_size` rows (or fewer) go through `draft.append`, and the rest through `propose`.
     Extra stats: `copy_rounds`, `copy_drafted`, `copy_accepted`. `drafted`, `accepted` and `rounds` are totals over both kinds of round.
     The time to build and update the index counts in the timing (building in `prefill_seconds`, the rest in `seconds`).
3. `bench/modal_lookup.py`, app `spec-decoding-lookup`, bf16, L4
   - Two prompt sets, each in its own container, run at the same time: `edits` (the same 50 problems as the probe, chosen with the same code, MAX_LEN 2048, MAX_NEW 1024) and `prompts48` (the 48 prompts, 128 new tokens, MAX_LEN 512).
   - GPU function: `timeout=7200`, `retries=0`, `single_use_containers=True`, `max_containers=2`. Load with `_load_and_warm`, then warm `verify` at COPY_BLOCK with the replay check. Note that `check_graphs` from `_load_and_warm` compares recordings with those at its last warm-up, so make sure the extra warm-up does not trip it, without weakening the check.
   - Runs in this order, all in the same container, `fail_on_recompile` on: dspark, copy, copy, dspark, plain. Save after every run: outputs, stats and per-round lists.
   - After the runs, for the first dspark and the first copy run against plain: how many outputs differ, and the top-two logit gap at the first difference, from an uncompiled prefill of prompt + shared tokens. Also whether the two runs of each kind are identical.
   - Entrypoint `main(which="both", n=50)` with `which` in edits, prompts48, both, validated before any remote call. `prompts48` always uses all 48. Results in `results/lookup-<stamp>-<id>/<set>.json`, with GPU name, precision, commit-free config and peak memory.
4. `bench/report_lookup.py <folder>`, no torch: per set and kind: decode tok/s and whole-answer tok/s (with prompt reading), mean of the runs plus each run, tokens per round, copy share of rounds, accepted per copy round. Speedups dspark/plain, copy/plain, copy/dspark, the last with a 95% bootstrap interval over prompts (10,000 resamples, seed 0) plus the median, the lowest and the highest per prompt and how many prompts got slower. Outputs that differ and the largest gap. Print and save `results/lookup_summary.json`. For `prompts48` also split code and chat.
5. `tests/test_lookup.py`: `CopyIndex.find` equals `report_copy.find_copy` on a few thousand small random token lists built up step by step (seeded, small vocabulary so that matches are common). On the tiny float32 models: `generate_lookup` equals `generate_plain` on prompts with much repetition and with none, with early end tokens, max_new 1, 2, 8 and 40, a cache too small for COPY_BLOCK near the end, and draft state after `append` + `propose` equal to one-by-one `propose` calls. At least one test must have copy rounds followed by DSpark rounds with more than 8 unread features, and assert that it did. Report numbers checked by hand.

## Constraints
- Smallest diff that works. No new dependency. Do not touch README.md, results/ or other existing files.
- Works with Transformers 4.51.3 (local) and 4.57.6 (container).
- Imports stay flat. Every local module that a container imports, also through another module at the top level, must be in that image. No build step after `add_local_*`.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_lookup.py tests/test_copy.py tests/test_dflash.py tests/test_dspark.py`
2. `uv run --isolated --with "transformers==4.57.6" pytest -q tests/test_lookup.py`
3. `uv run python -m py_compile *.py bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_lookup, report_lookup"`

## Break test
Skip `draft.append` and pass only the last rows to `propose`. The draft state test must fail (the output test may still pass, since the target checks every token). Revert.

Do not stop to ask for approval. Deliver the finished files.
