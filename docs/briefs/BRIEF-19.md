# Brief 19: read several prompts at once, compiled

On an H100 the batched decoder spends 33% of its time reading prompts at 16 slots and 55% at 64. Prompts are read one at a time, uncompiled, and then copied into the rows. Read them in groups, compiled, straight into the rows.

## Files
1. `batch.py`
   - `BatchTarget.prefill(ids, lengths, rows)`: ids (m, L) padded on the right, lengths (m,), rows (m,) slot indices. One forward over positions 0..L-1 with a causal mask. The keys and values are written to those rows of the existing cache, and attention uses only the fresh (m, L) keys and values. Other rows must not change. Returns the logits at each row's last real token (m, vocab), with the head run on those m positions only, and the features (m, L, F). Share the layer loop with `_with_features`, do not copy it.
   - `BatchDraft.prefill(features, rows)`: the draft's `prefill` for m rows, written to those rows. Padded slots may hold garbage: existing masks hide slots at or after a row's length, and later writes replace them. Check that this holds for the target and the draft, and say so in one short comment.
   - Compiled when the class was made with `compile=True` and the shape is one of the module constants `PREFILL_ROWS = (1, 4)` and `PREFILL_LENGTH = 64`. A group is padded to 1 or 4 rows by repeating its first prompt and row (same values, so the duplicate write is harmless). A group with a prompt longer than 64 tokens runs uncompiled with L = its longest prompt. Clone outputs like `step` does.
   - `generate_batch(..., batch_prefill=False)`. When True, all free slots that can take an arrived prompt are filled in groups of up to 4, in queue order, with one CPU copy of the first tokens per group. If a first token ends an answer, its slot is filled again. `single_target` is then only used for its config, and `single_draft` is not used. `prefill_seconds` measures the groups. Also add `prefill_groups` to the stats in this mode only. With False everything stays as it is today, stats keys included.
2. `bench/modal_batch.py`
   - `main(..., prefill="single")`: `single`, `batch` or `both`, validated before any remote call. `both` runs plain, spec, spec, plain with single and then the same with batch in the same container. Each run gets a `prefill` field. The compiled prefill shapes are warmed with the graph replay check before timing, only when batch is used. The comparison of spec and plain outputs is done for each mode. Also record how many spec outputs differ between the two modes.
   - Results of `single` stay as they are today.
   - `bench/modal_arrivals.py` must not change its behaviour.
3. `bench/report_batch.py`: one summary row per batch size and prefill mode (missing field means `single`), with `prefill` and `prefill_share` (prefill / total seconds) per kind. Print both. Old folders must still work.
4. Tests, in `tests/test_batch.py` and `tests/test_report_batch.py`: `BatchTarget.prefill` and `BatchDraft.prefill` on rows of different lengths match the single-request path (logits, features at real positions, and the next `step` and `propose`), also with a padded group, a used slot that held a longer answer before, and other rows unchanged. `generate_batch(batch_prefill=True)` equals `generate_plain` with and without a draft on 1, 3 and 5 slots, with early end tokens, `max_new` 1, a prompt longer than PREFILL_LENGTH (patch the constant to a small value) and with arrivals. Validation of `prefill`. Report grouping with hand-checked numbers.

## Constraints
- Smallest diff that works. No new dependency. Do not touch the other decoder modules, README.md or results/.
- `batch.py` must work with Transformers 4.51.3 (local) and 4.57.6 (container).
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_batch.py tests/test_report_batch.py tests/test_report_arrivals.py`
2. `uv run --isolated --with "transformers==4.57.6" pytest -q tests/test_batch.py`
3. `uv run python -m py_compile *.py bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_arrivals, modal_batch, report_batch"`

## Break test
Take the logits at position L-1 instead of each row's last real token. The equality tests must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
