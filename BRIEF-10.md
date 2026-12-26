# Brief 10: repeated runs with 48 prompts and error bars

Every DSpark number so far is one run on 16 prompts. Add a repeat benchmark.

## Files
1. `prompts48.json` exists already (24 code, 24 chat, the first 8 of each equal `prompts.json`). Do not edit it.
2. New `modal_repeat.py`, app `spec-decoding-repeat`. Reuse `modal_dspark.py`, `modal_dflash.py`, `int4.py`, `specdec.py` helpers and images. The GPU function runs ONE repeat for one precision (`bf16`, `int4-g32` or `int4-g32-hqq`): load the target, quantise if needed, build the compiled `DFlashTarget` (block size 8) and compiled `DSparkDraft`, warm up as `_run_dspark_sweep` does, then under `fail_on_recompile` run 48 prompts x 128 new tokens at temperature 0 for: eager plain, compiled plain, DSpark K. Rotate the order of these three by the repeat index, so drift does not always favour the same one. Rows use `_run_config` and `_save`.
   - Each repeat runs in its own fresh container, so container-to-container differences are part of the measured spread. Use `single_use_containers=True` if modal 1.3.4 supports it, otherwise `max_inputs=1`. Run repeats in parallel with at most 3 GPU containers.
   - Entrypoint `main(precision: str = "bf16", repeats: int = 3, k: int = 7, small: bool = False)`. `small` means 1 repeat, 2 prompts, 32 tokens.
   - The function's timeout is 5400 seconds. Commit the compile cache after warm-up.
   - Local results go to `results/repeat-<precision>-<stamp>-<id>/r<i>/...`. Reuse `_download_results`. If one repeat fails, keep the others, then raise.
   - Encode the 48 prompts inside a function that has the target tokenizer on the volume. `_check_prompts` needs an expected-count argument with the current values as default. Fail early if a prompt does not fit in 512 tokens.
3. New `report_repeat.py <folder>`: no torch import. Speed for a config in one repeat is total tokens / total decode seconds, the same rule as `report._speed`. Print and save (`results/repeat_<precision>_summary.json`) for each config: speed per repeat, mean, min and max over repeats, and acceptance. For the speedup over eager plain and compiled plain: the value per repeat, the pooled value, and a 95% interval from 10,000 bootstrap resamples (fixed seed) over PROMPTS, resampled within code and chat separately, pooling a prompt's repeats together. Also code and chat separately. Use numpy only.

## Constraints
- Old commands, file names and old results stay unchanged. Smallest diff that works.
- No Modal commands. No git commits or pushes. Do not touch README.md, .modal-profile or existing results. No secrets, workspace names or absolute home paths.

## Done criteria
1. `uv run pytest -q` exits 0 with old tests unchanged. New tests on synthetic rows: pooled speedup is exact, the interval collapses to the point value when every prompt has the same speedup, the interval contains the point value otherwise, the same seed gives the same interval, a missing prompt in one repeat raises.
2. `uv run python -m py_compile *.py` exits 0. `uv run python -c "import modal_repeat, report_repeat"` exits 0.
3. `git diff --exit-code results/` exits 0.

## Break test
Make the bootstrap resample repeats' rows independently per config instead of the same prompts for spec and plain. The "interval collapses" test must fail, so give prompts different absolute speeds in that test. Revert.

Do not stop to ask for approval. Deliver the finished files.
