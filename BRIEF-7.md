# Sprint 7: DSpark draft

Goal: beat DFlash (38.5 tok/s, 3.17 tokens per round) on the same Modal L4 benchmark with `deepseek-ai/dspark_qwen3_8b_block7`, revision `03326e5043815da1f81b109078b2889737c26017`. Read `dflash.py`, `modal_dflash.py`, `report_dflash.py`, `parity_dflash.py` and `test_dflash.py` first and reuse them. Reference code (MIT, data only, do not copy it into the repo): `<reference folder>`, the DeepSpec clone. Its path is in the prompt.

## How DSpark differs from DFlash
- Same 5-layer backbone, layer norms, `fc`, `hidden_norm`, target layers [1,9,17,25,33] and context cache.
- `block_size` is 7. The input is the seed plus 6 mask tokens. ALL 7 output positions are proposals: position 0 (the seed) predicts the first new token. DFlash drops position 0, DSpark does not.
- Config fields are at the top level (`target_layer_ids`, `mask_token_id`, `markov_rank` 256, `markov_head_type` "vanilla"), not in `dflash_config`. `rope_parameters` has rope_theta 1000000 in Transformers 5 format. Transformers 4.57.6 may ignore it and use theta 10000 silently. Handle that and test it.
- Vanilla Markov head: for i in 0..6, `logits[i] = lm_head(h[i]) + markov_w2(markov_w1(previous token))`, where previous is the seed for i=0 and then the token just chosen. `markov_w2.weight` is [vocab, 256].
- The checkpoint has its own `embed_tokens` and `lm_head`. If they equal the target's, share the target's and free the copies. If not, keep them. Print which case it was.
- `confidence_head` exists. Load and check its keys strictly, but do not use it: padded target passes cost about the same for 3 to 16 tokens. Say so in a comment.

## Scope
1. DSpark draft class (in `dflash.py` or a new `dspark.py`, whichever is the smaller diff). The whole proposal, including the 7 sequential Markov steps, runs inside ONE compiled graph with no Python sync and no `.item()`.
   - Temperature 0: argmax in the graph.
   - Temperature > 0: pass in Gumbel noise of fixed shape made outside the graph with the caller's generator, and pick argmax(logits.float()/T + noise). The q given to `accept` must be the softmax of the Markov-corrected logits at the same temperature, for the tokens really drafted.
2. Target verification pads to 8 tokens for DSpark. Generalise the hard-coded block size. DFlash must stay at 16 with unchanged behaviour.
3. Generation loop: share the DFlash loop if it stays simple. K can be 1 to 7. Keep the EOS, max_new, crop, histogram and stats behaviour.
4. `modal_dspark.py`: app `spec-decoding-dspark`, separate compile-cache volume `spec-decoding-dspark-compile-cache`, entrypoints `smoke(backend="hf")` and `main(backend="both")`, results in `results/dspark-[smoke-]<stamp>-<id>`. Import helpers from `modal_dflash.py` and refactor instead of copying. Sweep: eager plain, compiled plain, DSpark K=4, 5, 7 at temperature 0, K=7 at 0.8, then both plains again. Also DFlash K=15 at temperature 0 in the SAME container as the direct comparison, if both drafts fit in 22 GB with the target. Load them one after the other if they do not. Keep logit gaps, histograms and 60-repeat pass timings. The warm-up must cover every compiled shape.
   - llama.cpp: plain and K=7. The pinned revision knows DSpark. Look up the exact conversion and server flags in that revision's source (`gh api` or curl on raw.githubusercontent.com). If conversion fails, print it and run plain only.
5. `report_dflash.py` must read the new folders too, with a `draft` column when a folder has more than one draft, and write `results/dspark_summary.json` for them.
6. `parity_dspark.py <reference folder>`: tiny random models, compare our corrected logits and greedy tokens with the reference `Qwen3DSparkModel` over at least 3 rounds with different committed lengths. Limit 1e-4.

## Constraints
- No Modal commands. No git commits or pushes. Do not touch README.md, results/ or .modal-profile.
- No new dependencies. Smallest diff that works. No secrets, usernames, workspace names or absolute home paths in files.

## Done criteria
1. `uv run pytest -q` passes, old tests unchanged. New tests cover: strict load including rope theta, greedy equals plain for several K, max_new and EOS cases, exact output distribution at temperature 1 through the real Markov and Gumbel path, and draft cache equals a full recompute.
2. `uv run --with transformers==4.57.6 python parity_dspark.py <reference folder>` exits 0.
3. `uv run python -m py_compile *.py` exits 0, and `uv run python -c "import modal_dspark"` exits 0.
4. `uv run python report_dflash.py results/dflash-20261225T143827Z-36abd504` still prints the same DFlash table. Restore `results/dflash_summary.json` if it changes.

## Break tests (do each, confirm the failure, revert)
- Give `accept` the q from the uncorrected logits (no Markov bias). The distribution test must fail.
- Drop output position 0 as DFlash does. The parity check must fail.

Do not stop to ask for approval. Deliver the finished file.
