# Brief 26: copying without a draft, on Qwen2.5-Coder-32B

Qwen2.5-Coder-32B passes 31 of the 50 code edits, against 22 for Qwen3-8B, but it has no trained draft here. Build copying that needs only the target and time it against compiled plain decoding on one H100, one request at a time, greedy.

## Files
1. `lookup.py`
   - `CopyIndex(tokens, min_match=MIN_MATCH)`. Behaviour with the default stays exactly the same.
   - `generate_copy(target, prompt_ids, max_new, eos_ids, *, min_match=MIN_MATCH, accepted_per_round=None)`, under `torch.inference_mode()`. No draft, no features, no sampling. Target is a `StaticHFModel` or `HFModel` (`crop`, `prefill`, `forward`, `length`). Each round: take up to `min(COPY_LIMIT, remaining)` tokens from the index. If there are any and a padded `COPY_BLOCK` fits in the target's `max_len` (when it has one), check `seed + copied` in one `forward`. Otherwise `forward` the seed alone. Keep the matching prefix plus the target's own token, cut at the end token, crop the target, extend the index. At most one device-to-host sync per round. Same stats keys and timing points as `generate_lookup`. Output must equal greedy plain decoding.
2. `specdec.py`: `StaticHFModel` reads `config.head_dim`, which Qwen2 configs may not have. Use `getattr` with the same fallback. Nothing else changes there.
3. `bench/modal_copy_large.py`, app `spec-decoding-copy-large`
   - Reuse from `modal_edit_models`: `MODELS`, `model_path`, `model_ready`, `prepare` logic, `end_token_ids`, `load_lookup_problems`. Reuse `_graph_guards` and `_warm`, and `edit_prompt` for the prompts, built with the model's own chat template. Only model: `Qwen2.5-Coder-32B-Instruct`, bf16, sdpa.
   - One CPU function that makes sure the model is on the volume, before any GPU starts. One GPU function: H100, `max_containers=1`, `retries=0`, `single_use_containers=True`, `timeout=3000`.
   - Target: `StaticHFModel(net, 2048, (1, COPY_BLOCK))`, 1024 new tokens. Fail before generating if any prompt + 1024 + COPY_BLOCK does not fit. Warm both lengths with the CUDA graph guards (as `modal_fast.py` does), then run everything under `fail_on_recompile` and call `check_graphs()` after every prompt. Use the persistent compile cache volume as `modal_lookup.py` does. Call `target.crop(0)` before each prompt.
   - Runs, in this order: `copy4`, `copy1`, `plain`, `copy1`, `copy4`. `copy4` is `min_match=4` and `copy1` is `min_match=1`. `plain` is `generate_plain` on the same compiled target at temperature 0.
   - Results in `results/copy-large-<stamp>-<id>/`, one file per variant (`plain.json`, `copy4.json`, `copy1.json`), saved after each run. Each file: `model`, `revision`, `variant`, `min_match`, `gpu_name`, `config`, `peak_memory_bytes`, `problems` (rows with `id`, `text`, `token_ids`, `n_tokens`, `truncated`, from the first repeat, the format that `bench/modal_score_edits.py --answers` reads), `runs` (per repeat: `stats` and `accepted_per_round` per prompt), and `identical` (all repeats gave the same tokens). The copy files also get `compare`: how many answers differ from plain and the largest gap between the target's top two logits at the first difference.
   - Print progress every 10 prompts. `main(folder, n=50)`: `folder` is a saved `results/lookup-*` folder. `n` takes the first n problems, for a smoke run. Validate before any remote call.
   - Every local module that a container imports, also through another module at the top level, must be in that image. No build step after `add_local_*`.
4. `bench/report_copy_large.py`: from one result folder, write `results/copy_large_summary.json` (`--out NAME`, plain file name) and print a table. Per variant: decode tok/s and whole tok/s (prompt reading included) as total tokens over total seconds, per repeat and mean, tokens per round, share of copy rounds. Per copy variant against plain: speedup from mean decode seconds per prompt with a 95% bootstrap interval over prompts (reuse the helper of `report_lookup.py`), the same for whole time, median and range per prompt, prompts slower than plain, answers that differ, largest gap, median whole seconds per answer. Lengths can differ between variants, so also give the speedup from tok/s.
5. Tests in `tests/test_lookup.py`, `tests/test_copy_large.py`, no Modal calls: `CopyIndex` with `min_match` 1 and 2 against a brute-force search, `generate_copy` equal to plain on tiny Qwen3 and tiny Qwen2 models through both `HFModel` and `StaticHFModel` (uncompiled is fine), with early end token, `max_new` of 0, 1 and 2, a cache too small for a copy block, and prompts with repeats where copy rounds do happen (assert it), plus report numbers by hand and validation before remote calls.

Smallest diff that works. No new dependency. Touch no other existing file. No Modal commands, no git commits or pushes, no secrets, workspace names or absolute home paths. Do not download model weights. Works with transformers 4.51.3 (local) and 4.57.6 (container).

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_lookup.py tests/test_copy_large.py tests/test_specdec.py`
2. `uv run --isolated --with "transformers==4.57.6" pytest -q tests/test_lookup.py tests/test_copy_large.py`
3. `uv run python -m py_compile bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_copy_large, report_copy_large"`

## Break test
Make `generate_copy` keep one token more than matched. The equality tests must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
