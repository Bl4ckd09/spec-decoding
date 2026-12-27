# Brief 14: does speculative decoding still pay off with several requests at once?

The decoder handles one request. Before building a batched one, time the three GPU steps it would need at 1, 2, 4 and 8 requests: one plain target step (B x 1 tokens), one target check (B x 8 tokens) and one DSpark draft pass (B requests). Rows must have their own lengths, because each request accepts a different number of tokens. This is a probe, not a batched decoder: no accept loop, no scheduler.

## Files
1. `batch.py` (imports torch at the top, no modal):
   - `RowCache`: fixed key/value tensors per target layer, shape (B, kv_heads, max_len, head_dim), allocated once. `update(key, value, layer_idx, cache_kwargs)` writes each row at its own positions and returns the full tensors. The positions arrive as a (B, n) tensor in `cache_kwargs["cache_position"]`, which the Qwen3 attention passes through unchanged. Include whatever else the Qwen3 layers need from a cache.
   - `BatchTarget(model, target_layer_ids, batch, max_len, compile=False)`: `load_row(row, static_cache, length)` copies one row from the single-request StaticCache used by `DFlashTarget`. `step(ids, positions)` takes (B, n) ids and (B, n) positions and returns logits (B, n, vocab) and the concatenated target-layer features (B, n, ...). Follow `DFlashTarget._with_features` (same layers, features, norm, head, legacy layer handling). The mask is per row, shape (B, 1, n, max_len), visible where slot <= that row's position. Use `_compile` from `dflash.py`, `cudagraph_mark_step_begin`, and clone outputs.
   - `BatchDraft(draft, batch, compile=False)`: reuses the modules and weights of a loaded `DSparkDraft` (no copy of weights), with its own (B, ...) key/value tensors per layer. `load_row(row)` copies the current cache of the single draft. `propose(seeds, features, lengths)` with seeds (B,), features (B, 8, F) and lengths (B,) runs the greedy path of `DSparkDraft.forward` for B rows, all with 8 context tokens, and returns tokens (B, 7) and logits (B, 7, vocab). Do not change `dflash.py`, `dspark.py` or `specdec.py`.
2. `probe_batch.py`, app `spec-decoding-batch-probe`:
   - Reuse images, `gpu_options`, `PRECISIONS`, compile cache volumes, `prepare_repeat`, `_graph_guards` and helpers from `modal_repeat.py` and `modal_dspark.py`. Do not copy them. Set the TORCHINDUCTOR env vars as `_run_repeat` does. One GPU function per precision (`bf16`, `int4-g32`), L4, `timeout=3600`, `retries=0`, `single_use_containers=True`.
   - Load the target (quantise for int4-g32) and the draft once. For each B in (1, 2, 4, 8): take the first B of the 48 prompts cycling through code and chat, prefill each with an uncompiled single-request `DFlashTarget` and `DSparkDraft`, copy into the rows, then warm up and time `plain` (B x 1), `verify` (B x 8) and `draft`. Same cache length as the 48-prompt speed test. WARMUP 3 calls with the graph replay check, then 60 timed calls, `torch.cuda.synchronize` before and after each, median, p10 and p90, and fail if a graph is recorded again.
   - For each B also compare every row with the single-request path on the same input: fraction of equal argmax tokens for verify (over B x 8) and draft (over B x 7), and the largest absolute logit difference. Report them, do not raise.
   - Record peak GPU memory. If a B runs out of memory, record the error and stop going higher. Free the previous batch (`del`, `gc.collect()`, `torch._dynamo.reset()`, `torch.cuda.empty_cache()`) before the next B, and recreate the graph guards after the reset. Print one JSON line per B with `flush=True` and save after each B to the volume with a helper that already exists or a plain json write plus `volume.commit()`.
   - Entrypoint `main(precision="bf16", batches="1,2,4,8")`: validates both, runs, writes `results/batch-probe-<precision>-<stamp>.json`, prints the table.
   - Pure function `project(rows, tokens_per_round, round_overhead_ms)`: for each B, plain total tok/s = 1000 * B / plain_ms, speculative total tok/s = 1000 * B * tokens_per_round / (draft_ms + verify_ms + round_overhead_ms), and their ratio. `round_overhead_ms` does not grow with B. The table prints these with the constants TOKENS_PER_ROUND and ROUND_MS (measured in the 48-prompt runs, values below), where overhead = max(0, ROUND_MS - draft_ms - verify_ms at B=1). If B=1 was not run, print timings only.
3. `test_batch.py`: no network, no Modal calls. Use the tiny random models in `test_dspark.py` (float32, CPU). Rows with different lengths: `BatchTarget.step` logits and features match `DFlashTarget.verify` per row for n=8 and n=1, and `BatchDraft.propose` tokens and logits match `DSparkDraft.propose` per row (atol 1e-4). Changing one row's ids must not change another row. `project` gives hand-checked numbers.

Constants from the 48-prompt runs: TOKENS_PER_ROUND = bf16 3.652, int4-g32 3.561. ROUND_MS = bf16 84.59, int4-g32 46.88.

## Constraints
- Smallest diff that works. No new dependency. Do not touch README.md, results/ or existing Python files.
- Every local module that a container imports at the top level must be in that image's `add_local_python_source`. No build step after `add_local_*`.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria
1. `uv run pytest -q test_batch.py test_dspark.py` exits 0.
2. `uv run python -m py_compile *.py` exits 0 and `uv run python -c "import probe_batch, batch"` exits 0.

## Break test
Make the mask use row 0's positions for every row. The per-row test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
