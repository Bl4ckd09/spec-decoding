# Brief 22: time the copying decoder on an H100

`bench/modal_lookup.py` only runs on an L4. Add a GPU choice, the same way `bench/modal_batch.py` does it.

1. `bench/modal_lookup.py`: `main(which="both", n=50, gpu="L4")` with gpu in L4, H100, validated before any remote call. One extra Modal function per prompt set for the H100 with the same options apart from `gpu`. The run id is `lookup-<stamp>-<id>` on the L4 as today and `lookup-H100-<stamp>-<id>` on the H100. Store the choice as `gpu` in the config. Nothing else changes on the L4.
2. `bench/report_lookup.py`: `--out NAME`, a plain file name written under `results/`, default `lookup_summary.json` as today. Reject a name with a path in it. Print the GPU name for each set.
3. `tests/test_lookup.py`: validation of `gpu`, and `--out` including the rejected path.

Smallest diff that works. Touch no other file. No Modal commands, no git commits or pushes, no secrets, workspace names or absolute home paths.

Done criteria, all exit 0, from the repo root:
1. `uv run pytest -q tests/test_lookup.py`
2. `uv run python -m py_compile bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_lookup, report_lookup"`

Do not stop to ask for approval. Deliver the finished files.
