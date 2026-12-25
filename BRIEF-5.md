# Early-stop drafting and padded compiled lengths. Work only in ~/spec-decoding.
Smoke result on the L4: 0.6B draft, K=4, compiled: 1.80x eager plain. Draft step 7.9 ms compiled, 37.7 ms eager. Each compiled length costs about 2.5 min of warm-up. The target takes almost the same time for 3 to 9 tokens, so padding is nearly free.

## Scope
1. `specdec.py`
   - StaticHFModel: a call with n tokens uses the smallest compiled length L >= n. Pad the input to L with any valid token id, use consecutive positions, return only the first n logit rows, and advance `length` by n only. The padded cache entries are past `length`, so later calls mask or overwrite them. Capacity check uses L. No compiled length >= n means eager, as now.
     Exception to keep: prefill stays eager.
   - generate_spec: new keyword `min_confidence=0.0`. Before sampling draft token i (for i >= 1, and also i = 0), stop drafting for this round if the draft's largest probability is below min_confidence. The decision must use only the draft distribution BEFORE sampling, never the sampled token, so the output distribution stays exact. Put that reason in a one-line comment. At temperature 0, use the softmax of the raw logits at temperature 1 for the confidence. With min_confidence 0 there must be no extra sync and no behaviour change.
     A round with zero drafted tokens must work (target forward of the one pending token), including the very first round. Keep cache catch-up right when the draft falls 1 or more tokens behind: the draft may lag by more than 2 tokens after zero-draft rounds only if it never ran, so check what the lengths really are and handle them.
2. `test_specdec.py`: exact distribution test with min_confidence that really triggers early stops with toy models whose confidence differs per state (assert that both stopped and full rounds happen). A negative test: a stop rule that looks at the sampled token (discard a sampled token when its probability is low, then stop) must be detected by the same distribution test, if it truly biases the output. If it does not bias, explain in your report and leave it out. Greedy equality with min_confidence on the tiny Qwen3 for StaticHFModel. A padding test on CPU: let `_compiled` be the eager function so padding logic is tested without torch.compile, compare logits with unpadded.
3. `modal_fast.py`
   - Target compiled lengths (1, 9), draft (1, 2). Smoke uses the same lengths. timeout 3600. Set TORCHINDUCTOR_CACHE_DIR to a folder on the volume and commit the volume after warm-up, so later runs compile faster.
   - Order: eager plain, compiled plain, fixed K = 2, 4, 6, 8, then max K = 8 with min_confidence 0.3, 0.5, 0.7, compiled plain, eager plain. Rows and file names carry `min_confidence`. Smoke: K=4 fixed, and K=8 with 0.5.
   - Keep the graph-skip and recompile guards working.
   - New function `llama_pmin(draft, run_id, prompts)`: llama.cpp as in modal_app.llamacpp, K=8 with `--spec-draft-p-min` 0.3, 0.5, 0.7, plus one plain run, and K=4 with p-min 0. Reuse the server helpers. Same row format. Run it in `main` for both drafts.
4. `report_fast.py`: handle the new configurations and the llama.cpp rows (speedup against its own plain run). Keep it compact. In the JSON keep only the count of differing prompts and the first differing position per prompt, not every token.
## Constraints
- Do NOT run modal commands. No commits, no pushes, no README edits. Keep it small. No em dashes or semicolons in prose and comments.
## Done
- `uv run pytest -q` exits 0 in under 90 s. py_compile of all scripts exits 0. `uv run python -c "import modal_fast"` exits 0.
- Break test: make padding advance `length` by L, confirm a test fails, revert.
Do not stop to ask for approval. Deliver the finished file.
