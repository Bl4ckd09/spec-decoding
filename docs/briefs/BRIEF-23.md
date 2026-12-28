# Brief 23: do the fast code edits pass their tests?

`bench/modal_lookup.py` saved the answers of plain decoding, DSpark and copying for 50 CanItEdit problems, on an L4 and an H100. Score them. No GPU and no new generation.

`bench/edits_tests.json` exists: for all 105 problems `id`, `after` (reference solution) and `tests`. `bench/edits.json` has `id` and `before`.

## Files
1. `bench/modal_score_edits.py`, app `spec-decoding-score-edits`
   - Image: `debian_slim` with Python 3.12, `numpy`, `pandas`, `scipy`, `scikit-learn`, `autograd`, `z3-solver` and CPU `torch==2.7.1`, all pinned to versions that exist for Python 3.12 and work together. `build` steps first, `add_local_python_source` last.
   - Function `run_tests(programs)`: `block_network=True`, no volumes, no secrets, a timeout and few containers, like the one in `modal_code_quality.py`. It uses `code_tasks.run_program` with a 60 second limit per program.
   - Local entrypoint `main(folders)`: comma separated `results/lookup-*` folders. For each folder's `edits.json`, take the first run of each kind (`plain`, `dspark`, `copy`), decode the token ids with the Qwen3-8B tokenizer (pinned revision from `HF_REVISIONS`, `skip_special_tokens=True`), and take the code: the last fenced block as in `code_tasks`, the whole text if there is none. Program = code + newline + tests. Also score, for the same 50 problems, the reference `after` (should pass) and the unedited `before` (should mostly fail). Run each distinct program once and share the result.
   - Before scoring the answers, run the references. If one fails, print it and carry on, but mark the problem as `reference_failed`.
   - Save `results/edits-score-<stamp>-<id>/scores.json`: per problem the reference and `before` status, and per folder and kind the status, the last lines of the error and a hash of the code.
2. `bench/report_score_edits.py <folder>`, no torch: per GPU folder and kind: passed of all 50, and passed of the problems whose reference passes. For dspark against plain and copy against plain: how many problems only one of them passes, with ids, and how many answers have the same code. Print and save `results/edits_score_summary.json`.
3. `tests/test_score_edits.py`, no Modal calls: building a program, code from an answer with and without a fence, sharing of equal programs, the report numbers by hand, a reference that fails, and a mismatch between problem ids that must raise.

Reuse `code_tasks.py`. Smallest diff that works. Touch no other existing file. No Modal commands, no git commits or pushes, no secrets, workspace names or absolute home paths. Generated code must never run on the local machine, except the small hand-written programs in the tests.

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_score_edits.py`
2. `uv run python -m py_compile bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_score_edits, report_score_edits"`

Do not stop to ask for approval. Deliver the finished files.
