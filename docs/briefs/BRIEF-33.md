# Brief 33: DSpark in vLLM with fewer guesses to check

Does DSpark beat plain decoding with 128 requests when vLLM checks fewer guesses? vLLM 0.36.0, Qwen3-8B in bf16, one H100, the same queue as `bench/modal_race_batch.py::main`.

Scope: `bench/modal_race_batch.py`, `bench/report_race_batch.py`, `tests/test_race_batch.py`. No other files. Do not commit.

1. In `modal_race_batch.py` add `ADAPTIVE_SETUPS` with exactly these keys: `plain` (None), `dspark` (the existing `DSPARK`), `dspark3` (`DSPARK` with `num_speculative_tokens=3`), `adaptive` (`DSPARK` with `enable_adaptive_verification=True`). Do not change `SETUPS` or `EDIT_SETUPS`.
2. Add a Modal function `race_adaptive(run_id, prompts, sizes)` with the same image, GPU options and volumes as `race`. For each size it runs `_run_vllm(run_id, ADAPTIVE_SETUPS, slots, tokens, 512, MAX_NEW)` on the prompts repeated like `race` does. All sizes run in one container. It raises at the end if a setup failed. It does not run this repo's own decoder.
3. Add a local entrypoint `adaptive(sizes=...)` with the default from `SIZES` and the run folder prefix `race-adaptive`, in the style of `main`.
4. In `report_race_batch.py` the `--edits` report already fits any set of `vllm-*` files. Add an option `--out` with the summary file name. Default: `race_edits_summary.json` with `--edits`, else `race_batch_summary.json`. Keep the present behaviour when `--out` is absent.
5. Tests: one that checks `ADAPTIVE_SETUPS` (keys, that `adaptive` and `dspark` differ only in the one flag, and that the shared `DSPARK` dict is not changed), and one that checks `--out` writes to the named file (monkeypatch `RESULTS` to a temporary folder).

Keep it small. Reuse `_run_vllm`, `_cycle_prompts`, `_folder`, `_collect` and `_sizes`. No new dependencies. Do not start any Modal run.

Done when:
- `uv run pytest -q tests/test_race_batch.py tests/test_race.py` exits 0.
- `git diff --stat` shows only the three files.
- Break test: set `enable_adaptive_verification=False`, see the new test fail, then put it back.

Do not stop to ask for approval. Deliver the finished file.
