# Brief 12: does the 4-bit target write worse code than bf16?

Score Qwen3-8B in bf16 and 4-bit on 591 Python problems: HumanEval (164) and sanitized MBPP (427). Plain greedy batched generation, same as `modal_quality.py`. Run the generated programs only in isolated Modal CPU containers, never locally.

## Files
1. `modal_quality.py`: move the shared body of `eval_gsm8k` (model load, quantise, two passes, saving, progress) into one plain helper that takes the prompts (message lists), a dataset name for `_save` and a function that turns (index, text) into the row's extra fields including `correct` (may be None). `eval_gsm8k` calls it. Its rows, file names and behaviour must stay the same. Longest prompts still go first. Heavy imports stay inside functions.
2. `code_tasks.py`, stdlib only, no modal or torch import:
   - `load_tasks()` downloads both files with urllib, checks sha256, raises on mismatch, returns 591 dicts in a fixed order (HumanEval first): `index`, `dataset` ("humaneval" or "mbpp"), `task_id`, `entry_point`, `prompt` (user message), `preamble`, `tests`, `reference`.
     - https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz sha256 b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef
     - https://raw.githubusercontent.com/google-research/google-research/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/sanitized-mbpp.json sha256 ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9
   - HumanEval: message asks to complete the function and return the full function in one ```python block, then shows the prompt. `preamble` is the prompt text before the line `def <entry_point>(` (imports and helper functions). `tests` is `test` plus `check(<entry_point>)`. `reference` is prompt + canonical_solution.
   - MBPP: message has the task text, all of `test_list`, and asks for the function in one ```python block. `entry_point` is the function defined in `code` that `test_list` calls. `preamble` is empty. `tests` is `test_imports` then `test_list`. `reference` is `code`.
   - `extract_code(text, entry_point)`: the last fenced block that defines `entry_point`, else the last fenced block, else the whole text. An unclosed last fence runs to the end of the text.
   - `build_program(task, code)`: preamble, code, tests, joined by newlines.
   - `run_program(program, timeout=10)`: write to a new temp dir, run `sys.executable -I` on it in a subprocess with a minimal environment, cwd in that dir, stdin closed, and a new process group that is killed on timeout. Append a last line that prints a fresh random marker. Return "passed" only for exit code 0 AND the marker as the last stdout line, otherwise "timeout" or "failed", plus the last 300 characters of stderr. A program that calls `sys.exit(0)` early must not pass. Do not buffer unlimited output: send stdout/stderr to files and read only the tail.
3. `modal_code_quality.py`, app `spec-decoding-code-quality`:
   - GPU function `eval_code(run_id, precision, limit)` with the same image, options and `PRECISIONS` as `modal_quality.py`, plus the local sources it needs. No build step after `add_local_*`. Dataset name for `_save` is `code`. Rows also hold `dataset`, `task_id`, `entry_point`, and `correct` None. `limit` n takes the first n of each dataset.
   - CPU function `run_tests(programs)` on a small `debian_slim` image (python 3.12, numpy not needed unless a reference solution needs it), `block_network=True`, `restrict_modal_access=True`, no volume, no secrets, `cpu=1`, `memory=1024`, `timeout=900`, `max_containers=10`. It takes a list of (key, program) and returns (key, status, stderr tail).
   - Entrypoints: `main(limit=0, precisions="bf16,int4-g32", wait=True)` with run id `code-<stamp>-<id>`, same shape as `modal_quality.main`, `fetch(run_id)`, `score(run_id)` that downloads the rows, builds the programs locally as text only, runs them through `run_tests.map` in chunks of 40, and writes `results/<run_id>/exec.json` (list of `precision`, `index`, `status`, `error`), and `check_reference()` that runs all 591 reference solutions through `run_tests`, prints every one that does not pass, and exits non-zero if any fails.
   - Reuse `_download_results`, `_save` and the helper. Do not copy code.
4. `report_code_quality.py <folder>`, no torch: reads both row files and `exec.json`, raises if a row has no exec result or the question sets differ. For all, humaneval and mbpp: pass counts, accuracy, Wilson interval, paired table, difference in points with the paired bootstrap interval, exact McNemar p, truncated count, timeouts. Reuse `wilson_ci`, `mcnemar_exact_pvalue`, `paired_bootstrap_diff_ci` from `report_quality.py`. Print it and save `results/code_quality_summary.json`.
5. `test_code_quality.py`: no network and no Modal calls.

## Constraints
- Smallest diff that works. No new dependency. Do not touch README.md or results/.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria
1. `uv run pytest -q test_code_quality.py test_quality.py` exits 0. Tests cover: extraction (two blocks, example usage block after the solution, no fence, unclosed fence), `run_program` for pass, failed assert, early `sys.exit(0)`, endless loop with a 1 second timeout, a huge stdout, preamble helpers kept, report numbers on a tiny hand-made case, and missing exec rows raise.
2. `uv run python -m py_compile *.py` exits 0 and `uv run python -c "import modal_quality, modal_code_quality, report_code_quality"` exits 0.

## Break test
Make `run_program` ignore the marker. The early-exit test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
