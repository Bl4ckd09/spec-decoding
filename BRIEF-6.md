# Block-diffusion draft (DFlash). Work only in ~/spec-decoding.
Now: 0.6B draft, K=4, compiled: 30.6 tok/s, 2.0x eager plain. The 8B target pass takes about 68 ms of each 94 ms round, and it costs nearly the same for 1 to 16 tokens. So the next gain needs more accepted tokens per round. z-lab/Qwen3-8B-DFlash-b16 (MIT, pinned sha 9b41424b7109f9c5413454f481b09a82b85333f4, arXiv 2602.06036) is a 5-layer draft trained for Qwen3-8B in non-thinking mode. It drafts 15 tokens in ONE forward pass from the target's hidden states.

Reference code to read (data, do not import it in the repo): <reference folder>/dflash.py and utils.py, config next to that folder.

## Scope
1. New `dflash.py`, our own compile-friendly implementation:
   - `DFlashDraft`: module whose parameter names match the checkpoint (fc, hidden_norm, norm, layers.N.*), loaded from safetensors with strict=True. Embedding and lm_head come from the target.
   - Fixed shapes. Each round takes up to 16 new context feature rows (padded to 16) plus a block of 16 tokens (last committed token, then 15 mask tokens). Context keys and values go in a static cache at their absolute positions with index_copy_. Block keys and values are never cached. Attention reads the whole static cache plus the block, with a bool mask that shows only valid context positions, and every block position (not causal). Rotary positions are absolute, the same as in the reference.
   - Prefill context (the whole prompt) can run eager in any length.
   - `DFlashTarget`: static-cache target like StaticHFModel that also returns the concatenated hidden states of the 5 target layers (reference offset: hidden_states[layer_id + 1]). output_hidden_states may not work under torch.compile fullgraph in 4.57.6, so if needed run the layer loop yourself and test that logits equal the plain model call.
   - `generate_dflash(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids)`: k <= 15 uses only the first k draft positions. Same return values and stats as generate_spec, same `specdec.accept` for acceptance (draft tokens at temperature > 0 are sampled independently per position from q, so accept stays exact). Same EOS and max_new rules. Reuse specdec code. If a small refactor of generate_spec avoids duplicate code, do it only if all old tests stay green.
   - One compiled draft function that includes embedding, 5 layers, norm and lm_head on the drafted positions. One compiled target length of 16 (shorter checks are padded) and length 1 for plain decoding. mode reduce-overhead, fullgraph, clone outputs.
2. `test_dflash.py` (CPU, tiny random config, float32, small vocab, 2 to 3 draft layers): 
   - greedy generate_dflash equals plain greedy for several k, including max_new and EOS edges,
   - exact-distribution test at temperature 1 on a tiny target against enumerated target probabilities (short sequences, vocab about 6), with an always-accept mutation that must fail it,
   - fixed-shape draft (padded context, static cache) equals a straightforward full recomputation without cache, over several rounds with partial acceptance. This catches stale or misplaced context.
   - target logits and features equal `model(..., output_hidden_states=True)`.
3. `parity_dflash.py`: script that takes the reference folder path, builds the reference DFlashDraftModel and ours with the same tiny random weights, and compares draft logits over 3 rounds with different acceptance lengths. Run it with `uv run --with transformers==4.57.6 python parity_dflash.py <ref folder>` and report the largest difference.
4. `modal_dflash.py`: app `spec-decoding-dflash`. Reuse helpers from modal_app.py and modal_fast.py (graph guards, saving, download of results). Download the checkpoint at the pinned revision on CPU. `dflash_sweep`: eager plain, compiled plain, DFlash k = 4, 8, 12, 15 at temperature 0, k = 15 at temperature 0.8, compiled plain again, eager plain again. Same 16 prompts, 128 tokens, row format, compile cache on the volume, timeout 3600. For each greedy prompt that differs from compiled plain, record the first differing position and the top-2 logit gap of a plain replay there, as modal_app.sweep does. Also save a histogram of accepted tokens per round, and median wall ms of one draft pass and one 16-token target pass (60 repeats).
   `llama_dflash`: convert the draft with `convert_hf_to_gguf.py <draft> --target-model-dir <target> --outtype bf16` on CPU at the pinned llama.cpp revision, then llama-server with `--spec-type draft-dflash --spec-draft-n-max` 8 and 15, p-min 0, `-fa on`, plus one plain run. If conversion fails, print the reason and carry on without it.
   `smoke` (2 prompts, 32 tokens, k=15) and `main`.
5. `report_dflash.py`: summary JSON `results/dflash_summary.json` and a compact printed table: speed, speedup against both baselines, acceptance, tokens per round, prompts diverged with the largest logit gap, by prompt kind too.

## Constraints
- Do NOT run modal commands. No commits, no pushes, no README edits. Keep it small. No em dashes or semicolons in prose and comments.
## Done
- `uv run pytest -q` exits 0, all tests together under 120 s. py_compile of all scripts exits 0. `uv run python -c "import modal_dflash"` exits 0. The parity script passes with a difference below 1e-4.
- Break test: shift the context positions by one in the draft, confirm a test fails, revert.
Do not stop to ask for approval. Deliver the finished file.
