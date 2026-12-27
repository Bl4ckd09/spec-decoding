# Brief 20: would copying drafts from the prompt help on code edits?

In a code edit most of the answer repeats the input. Prompt lookup proposes the tokens that followed an earlier copy of the last few tokens, at no draft cost, and the target checks 16 or 32 at once. Before building it, find out how many rounds it would save on top of DSpark. This is a measurement plus a simulation, not a new decoder.

## Files
`bench/edits.json` exists: 105 problems from CanItEdit (MIT) with `id`, `name`, `instruction`, `before`.

1. `bench/modal_copy_probe.py`, app `spec-decoding-copy-probe`, bf16, L4, one request at a time
   - `edit_prompt(problem)`: "Edit the code below as instructed. Return the complete edited code in one code block, with no explanation.", a blank line, "Instruction: " + instruction, a blank line, and the code in a python block.
   - `MAX_LEN = 2048`, `MAX_NEW = 1024`, K=7, temperature 0. CPU function: encode all prompts with `_encode`, keep those where prompt + MAX_NEW + 40 fits MAX_LEN, print how many were left out, and take a fixed random 50 (`random.Random(0)`), sorted by id.
   - GPU function (`timeout=3600`, `retries=0`, `single_use_containers=True`): load with `_load_and_warm(..., max_len=MAX_LEN)`. For each problem:
     a. `generate_dspark` with `accepted_per_round`. Save token ids, the per-round list, the stats, decoded text and whether it was cut off.
     b. `accept_at`: for every position t of the answer, how many of the 7 tokens that DSpark proposes after answer token t equal the next answer tokens (0 to 7, counted up to the first miss and the end of the answer). Get the target features of prompt + answer in one uncompiled `prefill_with_features`, prefill the draft with the prompt's features, then walk the answer: `draft.propose(seed=token t, features=...)` with exactly the context that `_generate` would have given it, one new feature row per step. This uses the compiled draft pass.
     Save after every 10 problems.
   - Step times, 20 repeats, median: the check at block sizes 8, 17 and 33 (separate compiled `DFlashTarget`s with that `block_size`, warmed with the replay check, after the problems are done), the draft pass, and one plain step.
   - Entrypoint `main(n=50)`. Results in `results/copy-<stamp>-<id>/probe.json`: prompt ids, answer ids and all of the above.
2. `bench/report_copy.py <folder>`, no torch:
   - `find_copy(tokens, n, limit)`: the longest match of the last tokens (at least n, at most 16) earlier in `tokens` (prompt + answer so far), the latest one on a tie. Returns up to `limit` tokens that followed it. It must never look past the current position.
   - `simulate(problem, step_ms, n, limit)`: walk the answer from its first token. Each round: if a copy is found, it costs one check of limit + 1 tokens (16 -> 17, 32 -> 33) and accepts the longest correct prefix, else a DSpark round, which costs one check of 8 and draft passes, and accepts `accept_at[t]`. Every round adds one token of the target itself, and nothing goes past the end of the answer. The draft reads at most 8 context tokens per pass, so a DSpark round after copy rounds costs one draft pass per started 8 tokens it has not read, at least 1. Returns rounds, copy rounds, copied tokens accepted and total ms. With `limit=0` it is DSpark only.
   - `simulate` with `limit=0` must give the measured number of rounds. Print on how many problems it does, and the total rounds of both. bf16 rounding can make a few differ.
   - Print and save (`results/copy_summary.json`) for n in (2, 3, 4, 6, 8) and limit in (16, 32): tok/s, speedup over simulated DSpark only with a 95% bootstrap interval over problems (10,000 resamples, seed 0), share of rounds that copy, and tokens accepted per copy round. Main setting, fixed before the run: n=4, limit=16. For it also print the median and the range of the speedup per problem, and the share of answer tokens that sit in a copied run.
   - Also print measured DSpark tok/s and acceptance on these prompts.
3. `tests/test_copy.py`, no Modal calls: `find_copy` on hand-made lists (no match, tie, longest wins, no look-ahead, overlap with the current end), `simulate` with hand-checked costs including the draft catch-up, `limit=0` on a hand-made `accept_at`, the end of the answer, and `edit_prompt`. On the tiny float32 models of `test_dspark.py`: `accept_at` computed by the probe's helper gives, with `limit=0`, exactly the rounds that `generate_dspark` used.

## Constraints
- Smallest diff that works. No new dependency. Do not touch the decoder modules, README.md, results/ or other existing files.
- Imports stay flat. Every local module that a container imports, also through another module at the top level, must be in that image. No build step after `add_local_*`.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_copy.py`
2. `uv run --isolated --with "transformers==4.57.6" pytest -q tests/test_copy.py`
3. `uv run python -m py_compile bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_copy_probe, report_copy"`

## Break test
Let `find_copy` look one token past the current position. The no-look-ahead test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
