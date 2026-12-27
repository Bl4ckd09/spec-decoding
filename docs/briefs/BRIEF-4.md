# Compiled forward passes. Work only in ~/spec-decoding.
Why: the profile shows a 0.6B draft step takes 49 ms while the GPU works 7.8 ms. The rest is launch overhead. Goal: remove it with a static cache and torch.compile, and measure honestly.

## Scope
1. `specdec.py`: add `StaticHFModel(model, max_len, compiled_lengths=())` with the same interface as HFModel (`forward`, `prefill`, `crop`, `length`, `device`).
   - transformers StaticCache allocated once and reused across prompts. `length` is a Python int. `crop(n)` only moves it. Pass explicit `cache_position` each call. Stale entries past the current position must be masked (the causal mask from cache_position does this, prove it in a test).
   - Raise a clear error if a call would go past max_len.
   - Input lengths in `compiled_lengths` go through `torch.compile(..., mode="reduce-overhead", fullgraph=True)`. Every other length, and prefill, runs eager on the same cache. Call `torch.compiler.cudagraph_mark_step_begin()` before each compiled call and clone the logits, because CUDA graph outputs are overwritten by the next run.
   - It must work with transformers 4.51.3 (local tests) and 4.57.6 with torch 2.7.1 (Modal image). Check the StaticCache constructor in both.
   - `_prefill` must use `.prefill` for this class too. Do not change the algorithm in generate_plain, generate_spec or accept.
2. `test_specdec.py`: on the tiny float32 Qwen3 on CPU, StaticHFModel (no compile) gives the same greedy output as HFModel for plain and speculative decoding, partial and full acceptance, and after reuse for a second, shorter prompt (stale cache). A test that crop then a different token gives the same logits as a fresh model. If torch.compile runs on this Mac within the time budget add one compile test with the default backend, otherwise skip it and say so.
3. `modal_fast.py`: app `spec-decoding-fast`, reuse image, volume, helpers and `prepare` patterns from modal_app.py (see how profile_decoder.py does it). Function `fast_sweep(draft, run_id, prompts, small)`, L4, timeout 2400, retries 0, max_containers 2.
   - Draft compiled for input lengths 1 and 2. Target compiled for 1 and for K+1 of each K. max_len 512.
   - Warm up every compiled length at least 3 times before timing, and record the total warm-up seconds.
   - Temperature 0 only. Order: plain eager (HFModel, as before), plain compiled, spec K = 2, 4, 6, 8 with both models compiled, plain compiled again, plain eager again. 16 prompts, 128 tokens. Rows in the same format as modal_app, backend "hf-compiled" (and "hf" for the eager baseline), saved after every config. Record rounds, drafted, accepted, token_ids, peak VRAM.
   - After the sweep, measure median wall ms of one cached draft forward with 1 token, compiled and eager, 60 repeats.
   - `smoke` entrypoint (1 draft, 2 prompts, 32 tokens, K=4 only) and `main`. Copy results to local `results/`.
   - Fail loudly if CUDA graphs were skipped or a recompile happens during timed runs (use torch.compiler.set_stance or the recompile counters, whichever is reliable in 2.7.1).
4. `report_fast.py`: read a fast run folder, print and save `results/fast_summary.json`: speed, acceptance and speedup against BOTH baselines (eager plain and compiled plain), and tokens that differ from plain compiled.

## Constraints
- Do NOT run modal commands. No commits, no pushes, no README edits. Reuse code, keep it small. No em dashes or semicolons in prose and comments.
## Done
- `uv run pytest -q` exits 0 in under 90 s. py_compile of all scripts exits 0. `uv run python -c "import modal_fast"` exits 0.
- Break test: remove the length reset in crop, confirm a new test fails, revert.
Do not stop to ask for approval. Deliver the finished file.
