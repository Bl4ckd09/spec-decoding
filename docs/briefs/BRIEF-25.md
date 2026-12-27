# Brief 25: make the quality tests really greedy

`bench/modal_quality.py` (`_eval_prompts`, also used by `bench/modal_code_quality.py`) passes `do_sample=False` to `model.generate`. In transformers 4.57.6, `GenerationMixin._prepare_generation_config` replaces values that equal the library default with those of the model's own `generation_config` when that was saved by version 4.50 or later. Qwen3-8B has `do_sample=True`, so the tests sampled at temperature 1.

## Change
- One small helper in `bench/modal_quality.py`, `_prepare_greedy(model, max_new_tokens)` or similar. It builds the greedy config from the model's config (no sampling, no temperature, top-p, top-k or min-p, repetition penalty 1.0, one beam), assigns it to `model.generation_config`, and returns the keyword arguments for `generate`, with `use_model_defaults=False`. It calls `model._prepare_generation_config` with the same arguments and raises RuntimeError unless the effective config has `do_sample` False, one beam and repetition penalty 1.0.
- Read the end tokens from the original config first. `_eval_prompts` uses the helper before the first batch. Print one line with the effective settings.
- Each saved row gets `do_sample=False`, taken from the effective config.
- Behaviour is otherwise the same: passes, batches, retries, saving.
- Test in `tests/test_quality.py`, on the tiny model of `parity_dspark.py`: with a model config of do_sample=True, temperature 0.6, top_k 20, top_p 0.95, transformers_version 4.51.0, the effective config is greedy, and two `generate` calls with different torch seeds give the same tokens, equal to a hand-written argmax loop.

Smallest diff that works. Touch no other file. No Modal commands, no git commits or pushes. Works with transformers 4.51.3 (local) and 4.57.6 (container).

## Done criteria, all exit 0
1. `uv run pytest -q tests/test_quality.py tests/test_code_quality.py`
2. `uv run --isolated --with "transformers==4.57.6" pytest -q tests/test_quality.py`
3. `uv run python -m py_compile bench/*.py`

## Break test
Drop `use_model_defaults=False` and the assignment to `model.generation_config`. With transformers 4.57.6 the new test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
