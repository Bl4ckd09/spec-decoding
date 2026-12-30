# Brief 37: are the answers changed by the cache fix near ties?

Writing to the cache in place (`_write` in `batch.py`) changed many answers between the runs of 2026-12-29 and 2026-12-30. Check whether each change starts where the model itself is nearly undecided.

New files only: `bench/modal_change_gaps.py`, `tests/test_change_gaps.py`. Change no other file. Do not commit. Do not start any Modal run.

1. `collect_pairs(old_folders, new_folders)`, plain Python. It reads the `*.json` files of result folders of `modal_batch.py` (`batch`, `runs` with `kind` and `outputs`) and of the guesses runs (`runs` also have `k`, which is null for plain). A setting is (GPU, batch, requests, kind, k). The GPU comes from `gpu_name` ("NVIDIA L4", "A100", "H100"). A setting ran twice: use the first run of each. Raise `ValueError` when a new setting has no old one, when a setting is found in two old or two new folders, or when the two output lists differ in length. Request `i` used prompt `i % 48`. Return per setting: number of requests, number changed, and the unique `(prompt index, old answer, new answer)` with how often each came up. Pairs shared by several settings are measured only once on the GPU.
2. `first_difference(a, b)`: reuse `_first_diff` from `modal_batch`. One answer may be a prefix of the other. The end of the shorter one is then a missing token.
3. GPU function on one L4, image and options like `measure_gaps` in `modal_arrivals.py` (read it, follow it, and check that every module the file imports is in EVERY function's image, the CPU function included). For each unique pair: run the prompt plus the shared tokens through `DFlashTarget(..., compile=False)` with `prefill_with_features`, as `_compare_outputs` does. Take the logits as float. Record position, the two tokens, the top logit minus the second logit (`gap`), and for each of the two tokens the top logit minus its own logit (`old_below_top`, `new_below_top`). A missing token gives null. As a yardstick for how rare near ties are, also record for each of the 48 prompts the `gap` at every position of its new L4 batch 1 plain answer (one forward pass over prompt plus answer gives all positions. If `prefill_with_features` returns only the last logits, call the model directly).
4. `summarise(...)`, plain Python, per setting: requests, changed, unique, measured, missing tokens, largest `below_top` over both tokens, and the number of unique pairs where either token is more than 0.5 below the top. Also the share of all yardstick positions with `gap` <= 0.5.
5. `main(old: str, new: str)` takes comma-separated folders, calls the CPU prepare function for the prompts and the GPU function, writes `results/change_gaps_summary.json` with the summary and every measured pair, and prints one line per setting plus the yardstick line.

Tests with small made-up data and no GPU: pairs are counted and deduplicated, each `ValueError`, prefix answers, `summarise` flags a token 0.6 below the top even when the top two are nearly tied, and a missing token does not crash it.

Keep it small. No new dependencies.

## Done when

- `uv run pytest -q tests/test_change_gaps.py` exits 0.
- `uv run python -c "import sys; sys.path.insert(0,'bench'); import modal_change_gaps"` exits 0.
- `collect_pairs` on the real folders `results/batch-bf16-L4-20261229T12*`, `results/batch-bf16-A100-20261229T12*`, `results/guesses-H100-20261229*` against `results/batch-bf16-L4-20261230*`, `results/batch-bf16-A100-20261230*`, `results/guesses-H100-20261230*` works for every setting in the new folders. Expected changed counts: L4 batch 16 plain 118 of 192, A100 batch 64 plain 385 of 768, H100 batch 64 k=3 78 of 768.
- `git status --short` shows only the two new files and this brief.
- Break test: compare only the top two logits and ignore which tokens were picked, see the 0.6 test fail, then undo it.

Do not stop to ask for approval. Deliver the finished file.
