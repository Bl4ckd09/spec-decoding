# Brief 18: the batched decoder on faster GPUs

On the L4 the target check is close to the limit of its memory speed. Run the same bf16 decoder on an A100 40 GB and an H100, with up to 64 slots, and see where the time goes there.

## Files
1. `bench/modal_batch.py`
   - `main(..., gpu="L4", requests=48)`. `gpu` is `L4`, `A100` (Modal type `A100-40GB`) or `H100`, validated before any remote call. 4-bit stays L4 only (ValueError otherwise). Allowed batch sizes become 1, 4, 8, 16, 32 and 64. `requests` is at least 48 and cycles through the 48 prompts in their order. With `small` it must stay 48 and `small` works as now.
   - One thin GPU function per GPU type around `_run_batch`, all else equal (image, volumes, timeout, containers). The L4 functions keep their settings. Check the 48 distinct prompts with the existing helper before cycling.
   - After the warmup and before the runs, time 20 calls each of the plain step, the 8-token check and the draft pass with `_measure`, on the warmup inputs, and save the medians in the record as `step_ms` (`plain`, `check`, `draft`).
   - Each record also gets `gpu` (the requested type), `gpu_name` (from torch) and `requests`. Run id `batch-<precision>-<gpu>-<stamp>-<id>`.
   - `bench/modal_arrivals.py` uses `load_and_warm_batch`. Its behaviour must stay the same.
2. `bench/report_batch.py`
   - Read `gpu`, `L4` when missing. Raise ValueError if one folder mixes GPU types. Default file name for another GPU: `batch_<precision>_<gpu>_summary.json`. L4 names stay as they are.
   - When a record has `step_ms`, add `overhead_ms_per_round` per kind: decode ms per round minus the step times it uses (plain, or check plus draft). Print it.
   - `--price X` (dollars per GPU hour, positive): add and print `dollars_per_million_tokens` per kind from the mean total tok/s.
   - Add `requests` to the summary (number of prompts).
3. Tests: extend `tests/test_batch.py` and `tests/test_report_batch.py` for the validation (bad gpu, 4-bit on another GPU, too few requests, all before any remote call), the prompt cycling, the GPU default and mix error, the file names, and hand-checked overhead and price numbers.

## Constraints
- Smallest diff that works. No new dependency. Do not touch the decoder modules in the repo root, README.md or results/.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_batch.py tests/test_report_batch.py tests/test_report_arrivals.py`
2. `uv run python -m py_compile bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_arrivals, modal_batch, report_batch"`
3. `uv run python bench/report_batch.py results/batch-20261227T091408Z-d744e8f8 --out tmp_check.json` still prints 180.43 tok/s for spec at 8. Delete results/tmp_check.json afterwards.

## Break test
Leave the draft pass out of the overhead sum. The hand-checked test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
