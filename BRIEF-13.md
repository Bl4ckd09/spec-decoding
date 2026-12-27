# Brief 13: which target finishes a whole coding answer sooner?

4-bit is about 1.8x faster per token than bf16, but it wrote 1.7x more tokens on code. Time complete answers (until the end token, not a fixed 128 tokens) with the DSpark draft at K=7, temperature 0, on one L4 per precision, with two prompt styles.

## Files
1. `modal_repeat.py`: move the model load, quantise, draft load and warmup from `_run_repeat` into one plain helper with a `max_len` argument (default `MAX_LEN`), and call it from `_run_repeat`. Behaviour, order and output of `_run_repeat` must stay the same.
2. `modal_answer_time.py`, app `spec-decoding-answer-time`:
   - `MAX_LEN = 1536`, `MAX_NEW = 1024`, `K = 7`. `STYLES = {"normal": "", "code-only": "\n\nReturn only the code block, with no explanation."}`, the text is appended to the task's `prompt`.
   - `select_tasks(tasks, n)`: a fixed random sample (`random.Random(0)`) with HumanEval and MBPP in the same proportion as the full set (n=150 gives 42 and 108), sorted by index. For n >= len(tasks) return all.
   - CPU function `prepare_answers(n)`: load tasks with `code_tasks.load_tasks`, sample, encode both styles with `_encode`, and raise if any prompt + MAX_NEW + 7 exceeds MAX_LEN, naming the tasks. No silent dropping. Prompt id is `str(task["index"])`, kind is the dataset name. Return a dict style -> prompts.
   - GPU functions, one per precision (`bf16`, `int4-g32`), L4, same images, compile caches and `single_use_containers` as `modal_repeat.py` plus the sources needed, `timeout=3600`, `retries=0`. Each loads and warms once with `max_len=MAX_LEN`, then for each style runs `_run_config(..., backend "hf-compiled", variant f"answers-{style}", k=7, limit=MAX_NEW, precision=...)`, adds to each row `text` (decoded, special tokens skipped), `style`, `dataset`, `truncated` (last token is not an end token), and saves again with `_save`. The run id on the volume is `<run_id>-<precision>` so the two precisions cannot overwrite each other. If that style's file already exists on the volume with `text` in its rows, skip the style: Modal can take the machine back and restart the function. Print progress per style with elapsed seconds.
   - Entrypoints: `main(n=300, wait=True)` (run id `answers-<stamp>-<id>`, results in `results/<run_id>/<precision>/`, `--no-wait` spawns both and exits) and `score(run_id)`: download both precisions, build programs with `code_tasks.extract_code` and `build_program`, run them through the isolated CPU function `run_tests` of `modal_code_quality.py` (use `app.include`, do not copy it), and write `results/<run_id>/exec.json` with `precision`, `style`, `index`, `status`, `error`.
3. `report_answer_time.py <folder>`, no torch:
   - Per precision and style: mean and median seconds per answer (`prefill_seconds + decode_seconds`), mean tokens, tokens per second (total tokens / total decode seconds), passed, truncated.
   - Paired over tasks, with 95% bootstrap intervals over tasks (10,000 resamples, seed 0): ratio of total seconds 4-bit / bf16 for each style, for all tasks and per dataset, and code-only / normal for each precision. Also the number of tasks where 4-bit finished sooner.
   - Raise if task sets differ between any precision and style, or an exec row is missing. Print it and save `results/answer_time_summary.json`.
4. `test_answer_time.py`: no network and no Modal calls. The sample is fixed, has 42 and 108, and does not repeat. The report gives hand-checked numbers on a tiny case. Mismatched task sets and missing exec rows raise.

## Constraints
- Smallest diff that works. Reuse existing helpers, do not copy code. No new dependency. Do not touch README.md or results/.
- Every local module that a container imports at the top level must be in that image's `add_local_python_source`. No build step after `add_local_*`.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria
1. `uv run pytest -q test_answer_time.py test_repeat.py test_code_quality.py` exits 0.
2. `uv run python -m py_compile *.py` exits 0 and `uv run python -c "import modal_answer_time, modal_repeat, report_answer_time"` exits 0.

## Break test
Make the report use decode seconds only. The hand-checked test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
