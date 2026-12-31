# Brief 39: old code against new code on one GPU

Add `bench/modal_old_new.py`, `bench/report_old_new.py` and `tests/test_old_new.py`. Change nothing else. Do not commit. Do not start any Modal run.

PRs #38 to #44 changed the decoder and nobody timed them. Compare two commits of this repo in one H100 container.

1. Local entrypoint `main(old="9fd6042", new="HEAD", batch=64, requests=768, ks="3")`. The refs are needed when the image is built, at import time, so read them from the environment variables `OLD_REF` and `NEW_REF` (same defaults) and not from arguments. Resolve each to a full commit hash with `git rev-parse --verify <ref>^{commit}` and fail early if one is missing or if both are equal.
2. When `modal.is_local()`, unpack each commit with `git archive` into its own temporary folder and add it to the H100 image at `/opt/old` and `/opt/new` with `add_local_dir`. Only the root `*.py` files and `bench/` are needed. Start from the image `modal_probe_attention.py` uses. Any module this file imports must be in every function's image, the CPU `prepare` one included. In the container the module must import without git and without the folders being unpacked again.
3. The GPU function (same options as `guesses`: H100, same volumes, `single_use_containers`, timeout 3600) runs four child processes in the order old, new, new, old. Each child gets a clean `sys.path` with only its own tree's `bench/` and root ahead of site-packages, so that no module of the other version or of the mounted current sources can be imported. The child must assert that `batch`, `dspark`, `dflash`, `grouped`, `modal_batch` and `modal_probe_attention` were all loaded from its own tree. Look at how Modal puts local sources on the path (`/root`, `PYTHONPATH`) and handle it.
4. The child calls its own tree's `modal_probe_attention.guesses.local(run_id, prompts, batch, requests, ks)`. In the child make `modal.Volume.reload` and `modal.Volume.commit` do nothing before importing the tree, because only the parent may use the volumes. Pass the prompts through a JSON file. A failing child fails the run, with its output visible.
5. The parent commits the results volume after every child and the compile cache at the end. It records, in `meta.json`, both commit hashes, the order and the GPU name. Every child has its own folder: `<run_id>-1-old`, `<run_id>-2-new`, `<run_id>-3-new`, `<run_id>-4-old`, all with `run_id = oldnew-H100-<stamp>-<id>`. The entrypoint downloads all of them, also after a failure, into `results/<run_id>/<n>-<version>/`, with `meta.json` in `results/<run_id>/`.
6. `report_old_new.py <folder> [--out NAME]`: for plain and each k, the total tok/s of old and new (mean over all runs of a version, and the min and max), new divided by old, the step times (plain, check, draft) of old and new, and how many answers differ between old and new. Use the helpers in `report_guesses.py` and `report_batch.py`. The records of the old commit have no `differences`, which `report_guesses` accepts. Fail with a clear message if a child is missing or the GPU name differs between children.
7. Tests, all with fakes and temporary folders: the report on a small made-up run (check the ratio), a missing child fails, equal refs fail, and the child's path setup loads a module from the chosen tree when both trees and the current folder have one with the same name (run a real child process for that).

Keep it small. Follow the style of the neighbouring files.

## Done when

- `uv run pytest -q tests/test_old_new.py` exits 0.
- `uv run python -c "import sys; sys.path.insert(0,'bench'); import modal_old_new"` exits 0.
- `git status --short` shows only the three files and this brief.
- Break test: make the child put the other tree first, see the path test fail, then undo it.

Do not stop to ask for approval. Deliver the finished file.

# Follow-up after review

Same files, same rules.

1. Modal does not allow a build step such as `.env()` after `add_local_*`. Remove both `.env()` calls. Pass the two hashes from the entrypoint to `run` as an argument and write them to `meta.json` from there.
2. Do not drop `PYTHONPATH` in the child, Modal's own client may be found through it. Start the child with `PYTHONPATH` set to the parent's `sys.path` entries. In `_use_tree`, replace the allow list with a drop rule: remove empty entries and every folder that holds a `batch.py` or a `modal_batch.py`, then put the tree's `bench/` and root in front.
3. Remove the unused `old` and `new` arguments of `main`.
4. Change the path test to use a module named `batch`, and run it through `_run_child`'s real environment setup as far as possible. Redo the break test.

Do not stop to ask for approval. Deliver the finished file.
