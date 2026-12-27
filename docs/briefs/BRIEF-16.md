# Brief 16: batched decoding with the 4-bit target, and 16 requests

`bench/modal_batch.py` measures the batched decoder in bf16 at 1, 4 and 8 requests. Add the 4-bit target and 16 requests.

## Files
1. `bench/modal_batch.py`
   - `main(precision="bf16", batches="1,4,8", small=False)`. `precision` is `bf16` or `int4-g32`, validated before any remote call. Allowed batch sizes become 1, 4, 8 and 16.
   - Keep one shared plain function with the whole measurement and two thin GPU functions around it, one per precision, as `bench/probe_batch.py` does (`load_target(precision)`, the int4 image and `int4_compile_cache` for 4-bit). Commit and reload the compile cache that belongs to the precision. The bf16 measurement must stay the same.
   - Run id `batch-<precision>-<stamp>-<id>`. Each record gets a `precision` field.
2. `bench/report_batch.py`
   - Read `precision` from the records, `bf16` when it is missing. Raise ValueError if one folder mixes precisions.
   - Save bf16 to `results/batch_summary.json` as now, and 4-bit to `results/batch_int4-g32_summary.json`. Add `decode_ms_per_round` per kind (mean of the two runs, 1000 * decode_seconds / rounds) and print it.
   - `--out NAME` overrides the summary file name inside results/, so a second bf16 folder does not overwrite the first summary. Reject a NAME that contains a path separator.
3. `tests/test_report_batch.py`: cover the default precision, the mixed-precision error, the file names, `--out` and `decode_ms_per_round`. In `tests/test_batch.py` or a small addition there, check that a bad precision or batch size raises before any remote call.

## Constraints
- Smallest diff that works. No new dependency. Do not touch the decoder modules in the repo root, README.md, results/ or other files.
- Imports stay flat. Every local module that a container imports, also inside functions (`int4` for 4-bit), must be in that image. No build step after `add_local_*`.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_batch.py tests/test_report_batch.py`
2. `uv run python -m py_compile bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_batch, report_batch"`
3. `uv run python bench/report_batch.py results/batch-20261227T091408Z-d744e8f8` still prints the same speeds (180.43 tok/s for spec at 8).

## Break test
Make the report ignore the precision when it picks the file name. The file name test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
