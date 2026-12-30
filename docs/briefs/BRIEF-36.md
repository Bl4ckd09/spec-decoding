# Brief 36: write to the KV cache without copying it

A profile of one compiled plain step with 128 rows shows about 4.5 of 14.7 ms in 72 clones and 72 copy-backs of whole cache tensors. Cause: `_write` in `batch.py` uses `scatter_`. PyTorch 2.7.1 turns that into clone, scatter and copy back. Its pass `torch/_inductor/fx_passes/reinplace.py` can only keep these in place: `aten.index_put`, `aten._unsafe_index_put` and `_generalized_scatter`. `scatter` is not in the list.

Files you may change: `batch.py`, `bench/modal_profile_gap.py`, `tests/test_batch.py`, `tests/test_profile_gap.py`. No other files. Do not commit. Do not start any Modal run.

1. `_write` uses `index_put_` (or the indexed assignment that becomes it) on the full cache tensor, with a row index and the positions. No slice of the cache before the write: a view could stop the in-place pass. A batch smaller than the cache writes only its first rows. The states have shape (rows, heads, n, dim), positions (rows, n). Keep the cast to the cache dtype.
2. Fix both callers, `RowCache.update` and `BatchDraft._cache_context` / `_propose`. What attention reads stays the first `rows` rows. Same results as before, bit for bit.
3. The row index must not add a host to device transfer in each step. `torch.arange` on the device inside the compiled function is fine.
4. `modal_profile_gap.py`: `main(slots=128, vllm=True)`. With `--no-vllm` the vLLM part is skipped. The rest is unchanged, and the report already handles a missing part.
5. Tests: `_write` gives the same cache as `scatter_` for a full and a smaller batch, one and several positions, uneven positions per row, and leaves other rows and positions alone. One test guards the cause: `_write` calls no `scatter` (for example with a `TorchDispatchMode` that records the operations and expects `index_put_`).

Keep the diff as small as possible. No new dependencies.

## Done when

- `uv run pytest -q tests/test_batch.py tests/test_grouped.py tests/test_profile_gap.py` exits 0.
- `uv run --isolated --with "transformers==4.57.6" pytest -q tests/test_batch.py` exits 0.
- `git status --short` shows only the files named above and this brief.
- Break test: put `scatter_` back, see the guard test fail, then undo it.

Do not stop to ask for approval. Deliver the finished file.
