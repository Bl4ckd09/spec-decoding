# Brief 15: a batched speculative decoder

Brief 14 timed the batched GPU steps and projected a gain of about 2.7x over batched plain decoding at 8 requests. Build the real greedy decoder around those steps and measure it on the 48 prompts at 1, 4 and 8 requests.

## Files
1. `batch.py`
   - `BatchDraft.propose(seeds, features, lengths, counts)`: each row now has its own number of real context tokens, `counts` (B,), 0 to 8. Features stay padded to (B, 8, F). The block starts at `lengths + counts`, as in the single-request `_run_proposal`. The mask must hide the padded slots.
   - `generate_batch(target, single_target, prompts, max_new, eos_ids, draft=None, single_draft=None)` under `torch.inference_mode()`: greedy decoding of a list of token-id lists on `target.batch` slots. With a `draft` it speculates with K=7, without one it is batched plain decoding through the same scheduler. Returns (outputs in prompt order, stats).
     - Slots are filled from a queue in prompt order. When a slot's answer ends (end token or `max_new`), it takes the next prompt at once. Prefill is single-request, uncompiled, through `single_target` and `single_draft`, then `load_row`. The other rows wait meanwhile.
     - A row's pending token and cache length follow `_generate` in `dflash.py`: the last emitted token is pending, features of the seed and accepted tokens become the next draft context.
     - One round: propose, check 8 tokens for every row, accept on the GPU with tensor ops (longest prefix where the proposal equals the target argmax, then the target's own token), and copy to the CPU once per round (one `.tolist()` or `.cpu()` of a single tensor). No per-row GPU sync in the round.
     - Always check 8 tokens. Cut the emitted tokens at the end token and at `max_new` on the CPU, so the output equals greedy decoding.
     - Idle slots (queue empty) keep running with safe positions and never affect other rows or the stats.
     - Raise ValueError before starting if a prompt is empty or prompt + max_new + 8 exceeds `max_len`, or if exactly one of `draft` and `single_draft` is given.
     - Stats: `total_seconds` (everything, with a device sync at both ends), `prefill_seconds` (sum of refill time, synced), `decode_seconds` (total minus prefill), `rounds`, `row_rounds` (rounds summed over active rows), `drafted`, `accepted`, and per prompt `finish_seconds` since the start and `tokens`. Count accepted as `_generate` does.
2. `probe_batch.py`: only the changed `propose` call (counts of 8). Its behaviour must stay the same.
3. `modal_batch.py`, app `spec-decoding-batch`:
   - One bf16 GPU function on L4, `timeout=3600`, `retries=0`, `single_use_containers=True`, `max_containers=3`, one call per batch size with `starmap`, so the sizes run in parallel. Reuse images, options, prompt preparation, load code and helpers from `probe_batch.py`, `modal_repeat.py` and `modal_dspark.py`. If the load code in `probe_batch.py` is needed, move it to a helper there and use it in both places.
   - Per batch size: load, warm up the plain, check and draft steps with the graph replay check, then run plain, spec, spec, plain over all 48 prompts with 128 new tokens, and fail if a graph is recorded again. The second run of each kind shows the noise. Save after each run to the volume.
   - After timing, find the first difference between the spec and plain outputs for each prompt. For each, run `single_target` once over the prompt plus the shared tokens and record position, both tokens and the gap between the top two logits. Record how many outputs differ. Also record whether the two spec runs gave the same tokens, and peak GPU memory.
   - Entrypoint `main(batches="1,4,8", small=False)`: `small` uses 4 prompts and 32 tokens. Writes `results/batch-<stamp>-<id>/b<batch>.json` with the token ids and all stats. If one batch size fails, still save the others, then raise.
4. `report_batch.py <folder>`, no torch: per batch size and kind, total tok/s (all tokens / total seconds) and decode tok/s (all tokens / decode seconds), each as the mean of the two runs with both values shown, the ratio spec / plain for both measures, tokens per round per active row, mean active rows, mean finish time per request, outputs that differ and the largest logit gap at a first difference. Print it and save `results/batch_summary.json`. Raise if a run is missing.
5. `test_batch.py`: update for `counts`. Add, on the tiny float32 CPU models, no Modal calls: with 5 prompts of different lengths on 1, 2 and 3 slots, `generate_batch` with and without a draft equals `generate_plain` from `specdec.py` per prompt, also when an end token stops some rows early and when `max_new` is 1. The stats add up (tokens, row_rounds). Bad input raises. `BatchDraft.propose` with counts 0, 3 and 8 in one batch matches `DSparkDraft.propose` per row.
6. `test_report_batch.py`: hand-checked numbers on a tiny case, and a missing run raises.

## Constraints
- Smallest diff that works. No new dependency. Do not touch README.md, results/ or any other existing Python file.
- `batch.py` must work with Transformers 4.51.3 (local) and 4.57.6 (container).
- Every local module that a container imports at the top level must be in that image's `add_local_python_source`. No build step after `add_local_*`.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria, all exit 0
1. `uv run pytest -q test_batch.py test_report_batch.py test_dspark.py`
2. `uv run --isolated --with "transformers==4.57.6" pytest -q test_batch.py`
3. `uv run python -m py_compile *.py` and `uv run python -c "import modal_batch, probe_batch, report_batch"`

## Break test
Accept one token too many in the batched accept step. The equality test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
