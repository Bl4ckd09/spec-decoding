# Brief 24: does a stronger coding model get more code edits right?

Qwen3-8B passes 22 of 50 CanItEdit problems with plain decoding. Before adding copying to a larger model, find out whether one is clearly better. Quality only, no speed claims, no speculative decoding.

## Files
1. `bench/modal_edit_models.py`, app `spec-decoding-edit-models`
   - `MODELS`: `Qwen2.5-Coder-32B-Instruct` at revision 381fc969f78efac66bc87ff7ddeadb7e73c218a7 and `Qwen3-Coder-30B-A3B-Instruct` at revision b2cff646eb4bb1d68355c01b18ae02e7cf42d120, both from the `Qwen` org, bf16.
   - `prepare(model)`: CPU function that downloads the model to the volume at the pinned revision (json, safetensors, txt, jinja), with a 3600 second timeout. Skip the work when it is already complete. Prepare both models in parallel before any GPU starts.
   - `answer(run_id, model, problems)`: one H100, `max_containers=1`, `retries=0`, `single_use_containers=True`, `timeout=2400`. So the two models run one after the other on one GPU at a time. Prompts come from `modal_copy_probe.edit_prompt` and the chat template of that model. Greedy `model.generate`, left padding with an attention mask, batches of 8 sorted by prompt length, 1024 new tokens.
     Both models ship a repetition penalty in `generation_config`. Turn it off (1.0), and also the sampling settings, so that this is plain greedy decoding like the saved Qwen3-8B answers.
     Stop at every end token of the model. Save after each batch: id, text, token ids, number of tokens, cut off or not. Print progress, the seconds spent and peak memory.
   - `main(folder, models="")`: `folder` is a saved `results/lookup-*` folder. Use exactly its 50 problem ids, in that order, with the problem texts of `bench/edits.json`. Validate the names in `models` (comma separated, empty means both) before any remote call. One model failing must not lose the results of the other. Results in `results/edit-models-<stamp>-<id>/<model>.json`.
   - Reuse the images and helpers that exist. Every local module that a container imports, also through another module at the top level, must be in that image. No build step after `add_local_*`.
2. `bench/modal_score_edits.py`: `main(folders, answers="")`. `answers` is an optional `results/edit-models-*` folder. Each of its model files is scored on the same problems as an extra run named after the model, with the saved text. Ids must match. Without `answers` everything stays as it is.
3. `bench/report_score_edits.py`: when model answers are present: passed of 50 per model, a 95% Wilson interval, how many were cut off, and against the plain Qwen3-8B run of the first folder: ids that only one of them passes and the exact McNemar p-value (reuse a helper if the repo has one). `--out NAME`, plain file name under `results/`, default as today.
4. Tests in `tests/test_score_edits.py` and `tests/test_edit_models.py`, no Modal calls: validation before remote calls, the id order, the generation settings (repetition penalty off, no sampling), id mismatch, and report numbers by hand.

Smallest diff that works. No new dependency. Touch no other existing file. No Modal commands, no git commits or pushes, no secrets, workspace names or absolute home paths. Do not download model weights. Generated code must never run on the local machine.

## Done criteria, all exit 0, from the repo root
1. `uv run pytest -q tests/test_score_edits.py tests/test_edit_models.py`
2. `uv run python -m py_compile bench/*.py` and `PYTHONPATH=.:bench uv run python -c "import modal_edit_models, modal_score_edits, report_score_edits"`

Do not stop to ask for approval. Deliver the finished files.
