# Brief 9: DSpark with a 4-bit target

`probe_int4.py` showed that a 4-bit Qwen3-8B target (torchao 0.12.0, group size 32) checks 8 tokens in 35.7 ms on the L4, against 67.9 ms in bf16. Integrate it in the DSpark benchmark.

## Changes
1. New `int4.py` with one function `quantise_target(model, *, group_size=32, hqq=False)`. It calls `quantize_` with `Int4WeightOnlyConfig(group_size=..., use_hqq=hqq, set_inductor_config=False)` on every `nn.Linear` except `lm_head`, under `torch.no_grad()`, and raises unless the number of quantised layers is 7 x `model.config.num_hidden_layers`. torchao is imported inside the function. `lm_head` stays bf16 because the draft shares it.
2. `probe_int4.py`: use `quantise_target`. Add a variant `int4-g32-hqq`. Add an entrypoint option `--variants` (comma list, default all). bf16 always runs first because it makes the reference tokens.
3. `modal_dspark.py`: add `target_bits: int = 16` to `main`, `smoke` and `dspark_sweep`, and `hqq: bool = False`. With 16 the behaviour, file names and rows are unchanged. With 4:
   - quantise the target right after loading, before `torch.inference_mode()` starts. The DSpark draft stays bf16.
   - run DSpark K=4, 5, 7 at temperature 0 and K=7 at 0.8, the eager and compiled plain baselines before and after, the timing metrics and the mismatch replay, all on the 4-bit target.
   - skip the DFlash phase and the llama.cpp backend. Raise a clear ValueError if the backend is not `hf`. Reject values other than 4 and 16.
   - rows carry precision `int4-g32` or `int4-g32-hqq` in place of `bf16`. The run folder prefix is `dspark-int4`. The metrics row records precision and the target's weight memory.
   - the image needs `torchao==0.12.0`. Do not change the image or the compile cache that the 16-bit path uses. A second function that shares the same body is fine.
4. `_run_config` in `modal_dflash.py` gets a `precision="bf16"` keyword passed to `_row`.
5. `report_dflash.py` must read a `dspark-int4-*` folder and print the same table, with a summary written to `results/dspark_int4_summary.json`. A summary for an old folder must stay byte-identical.

## Constraints
- Smallest diff that works. Reuse existing helpers. No new local dependency: torchao is not installed locally, so tests replace it with a stub.
- No Modal commands. No git commits or pushes. Do not touch README.md, .modal-profile or existing result files. No secrets, workspace names or absolute home paths.

## Done criteria
1. `uv run pytest -q` exits 0 with old tests unchanged. New tests: the filter covers all linear layers except `lm_head` and a wrong count raises; `target_bits=8` and `target_bits=4` with backend `llama` raise; the report reads an int4 folder.
2. `uv run python -m py_compile *.py` exits 0. `uv run python -c "import modal_dspark, probe_int4"` exits 0.
3. `uv run python report_dflash.py results/dspark-20261225T155111Z-ea023828` leaves `results/dspark_summary.json` unchanged by `git diff --exit-code results/`.

## Break test
Include `lm_head` in the filter. The filter test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.
