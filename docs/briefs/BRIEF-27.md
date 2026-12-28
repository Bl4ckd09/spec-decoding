# Brief 27: the 32B copying test on code edits that were never used

The rule "copy after 1 matching token" was picked on a replay of the same 50 edits that it was timed on. Time both rules, unchanged, on the CanItEdit problems outside those 50.

## Files
1. `bench/modal_copy_large.py`: `main(folder, n=50, unseen=False)`. With `unseen`, the problems are every id in `bench/edits.json` that is not among the 50 ids of `folder`, in file order, and `n` is ignored (all are used). In `run`, a prompt that does not fit in the cache is an error as today, unless the new argument `skip_long=True` is passed (the unseen run does that): then it is left out, printed, and its id is stored in `config["left_out"]`. Raise if nothing is left. Run id prefix `copy-large-unseen-`. Everything else, including both rules, the run order and the default path, stays the same.
2. `bench/modal_score_edits.py`: `main(folders="", answers="")`. With no folders but with `answers`, the problem ids come from the first answer file, all answer files must have the same ids, and only reference, unedited code and the model answers are run. Neither given is a ValueError before any remote call. With folders nothing changes.
3. `bench/report_score_edits.py`: accept scores without folders when there are models. Then each model that is not `plain` is compared with the `plain` answers: ids only one of them passes, exact McNemar p and the number with the same code. Without `plain`, leave the comparison out. The output with folders stays the same.
4. Tests in `tests/test_copy_large.py` and `tests/test_score_edits.py`, no Modal calls: unseen ids are disjoint from the 50 and together with them give all of `edits.json`, the left-out logic (put it in a small function that can be tested without torch), scoring without folders, id mismatch between answer files, and report numbers by hand.

Smallest diff that works. No new dependency. Touch no other existing file. No Modal commands, no git commits or pushes, no secrets, workspace names or absolute home paths. Generated code must never run on the local machine.

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_copy_large.py tests/test_score_edits.py tests/test_edit_models.py`
2. `uv run python -m py_compile bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_copy_large, modal_score_edits, report_score_edits"`
3. `uv run python bench/report_score_edits.py results/edits-score-20261228T110334Z-fdd81b95 --out tmp_check.json` gives the same content as `results/copy_large_score_summary.json`. Delete `results/tmp_check.json` afterwards.

## Break test
Make the unseen selection include one of the 50 ids. The test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
