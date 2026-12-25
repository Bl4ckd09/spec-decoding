# Sprint contract: speculative decoding from scratch

Work only in ~/spec-decoding. Keep it small. No frameworks, no extra abstractions.

## Scope
1. `specdec.py` (torch only at import, transformers imported lazily)
   - `accept(p, q, drafted, gen)`: Algorithm 1 of arXiv 2211.17192. p has K+1 rows (target), q has K rows (draft).
     Accept token i with prob min(1, p_i/q_i). On the first reject, sample from normalised max(p-q, 0).
     If all K are accepted, sample the bonus token from p[K]. Returns (n_accepted, next_token).
   - Temperature 0 uses one-hot p and q through the same code path.
   - `generate_plain(target, prompt_ids, max_new, temperature, gen, eos_ids)` and
     `generate_spec(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids)`.
     Return tokens plus stats: drafted, accepted, rounds, seconds. Never exceed max_new. Stop at EOS, even inside a drafted block.
     One target forward per round. Trim both KV caches after each round. Handle the all-accepted case, where the draft cache lacks the last drafted token.
   - Small model wrapper with `forward(new_ids) -> logits for each new position`, `crop(n)`, `length`. One HF version (DynamicCache, cache.crop) and one toy Markov version for tests.
   - Do NOT use the HF `assistant_model` or any built-in speculative decoding.
   - CUDA timing calls torch.cuda.synchronize(). Prefill is timed apart from decode. Speed is decode tokens / decode seconds.
2. `test_specdec.py` (pytest, CPU, under 60 s)
   - Toy models, vocab about 8, fixed seeds. Many samples of generate_spec vs the EXACT target distribution over short sequences (length >= 3, so it spans rounds). Chi-square or total variation with a justified threshold. K = 1, 2, 4.
   - Same test must FAIL with a broken accept rule (always accept) and with a wrong resample (sample from p, not max(p-q,0)). Include both as permanent negative tests that assert the detector fires.
   - Greedy spec output equals greedy plain output, for a good and a bad draft.
   - A tiny random-init Qwen3 (transformers config, CPU, float32, no download): greedy spec equals plain, and cache lengths are right after partial and full acceptance.
   - EOS inside a drafted block, and max_new limits.
3. `prompts.json`: 8 code prompts and 8 chat prompts, original text.
4. `modal_app.py`: app `spec-decoding`, gpu L4, a Modal Volume for HF weights and GGUF files, results written to the volume after every config and copied to local `results/`.
   - Pin versions. Models Qwen/Qwen3-8B with drafts Qwen/Qwen3-0.6B and Qwen/Qwen3-1.7B, bf16, sdpa, chat template with enable_thinking=False. Download on a CPU function, not on the GPU.
   - `sweep(draft)`: one container per draft. Warm up first, then plain baseline at start AND end (drift check), then K = 2, 4, 6, 8. 128 new tokens, 16 prompts, temperature 0 and 0.8. Rows are per prompt: draft, k, temperature, kind, tokens, decode seconds, drafted, accepted, rounds, peak VRAM.
   - At temperature 0, compare spec tokens with plain tokens. For each mismatch record position and the target's top-2 logit gap there (bf16 results can differ with batch shape).
   - `llamacpp(draft)`: image from ghcr.io/ggml-org/llama.cpp:full-cuda (record its version). Convert the same HF weights to bf16 GGUF on CPU. Run llama-server with all layers on GPU, no draft, then `--spec-type draft-simple -md ... --spec-draft-n-max K` for the same K, set the draft p-min to 0. Check flags against `llama-server --help` in the image. Same prompts, temperature 0, 128 tokens, speeds from the response `timings`. If bf16 conversion fails, use the official Q8_0 GGUFs and label them.
   - `smoke` entrypoint: 2 prompts, 32 tokens, one K, both paths.
   - Every GPU function: timeout 2400, retries 0, max_containers 2.
5. `report.py`: reads results/, writes `results/summary.json` and `results/chart.png` (speedup vs K and speedup vs acceptance, own code and llama.cpp, line at 1.0x). It must read real result files and stop with an error if they are missing.
6. `pyproject.toml` (uv), `.gitignore`. This Mac is Intel, so torch there is at most 2.2.2: use Python 3.12, numpy<2 and a transformers version that works with that torch. The Modal image may use newer pins.

## Constraints
- DO NOT run any `modal` command. Claude Code runs those, because they spend money.
- No commits, no pushes, no invented numbers. No README.
- No em dashes or semicolons in prose and comments.

## Done criteria
- `uv run pytest -q` exits 0 in under 60 s of test time.
- `uv run python -m py_compile specdec.py modal_app.py report.py` exits 0.
- Break test: change `accept` to always accept, confirm the distribution test fails, then revert.

Do not stop to ask for approval. Deliver the finished file.
