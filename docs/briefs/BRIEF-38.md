# Brief 38: run the fewer-guesses test on the L4 and A100

Change only `bench/modal_probe_attention.py` and one test file that already covers it (or `tests/test_report_guesses.py` if none does). Do not commit. Do not start any Modal run.

1. `fewer(sizes="64x768,128x1536", ks="2,3,4,7", gpu="H100")`. `gpu` is one of L4, A100 or H100, anything else raises `ValueError` before any Modal call. The A100 has 40 GB, the same as in `modal_batch.py`.
2. `guesses` stays the H100 function. Add the smallest thing that runs the same body on the other two GPUs, the way `modal_batch.py` does it with `run_batch_bf16_a100` (a second and a third `@app.function` that call the first with `.local`).
3. The run folder is `guesses-<GPU>-<stamp>-<id>`. If the body stores or checks a GPU name anywhere, it must be right for each GPU.
4. With no `gpu` argument everything stays as it is now.
5. Test: a wrong GPU raises, and each GPU picks its own function and folder name. Use fakes, no Modal calls.

Keep the diff as small as possible.

## Done when

- `uv run pytest -q tests/test_report_guesses.py` and the test file you changed exit 0.
- `uv run python -c "import sys; sys.path.insert(0,'bench'); import modal_probe_attention"` exits 0.
- `git status --short` shows only the files named above and this brief.
- Break test: send the L4 to the H100 function, see the test fail, then undo it.

Do not stop to ask for approval. Deliver the finished file.
