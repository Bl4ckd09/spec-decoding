# Brief 35: where vLLM's plain step is faster than ours

With 128 requests, plain decoding in vLLM 0.36.0 is about 2x faster than our `batch.py` (Qwen3-8B, bf16, one H100). Measure where the time of one plain decode step goes in both engines. Only plain decoding, no draft. Measure, do not optimise.

Files you may add: `bench/modal_profile_gap.py`, `bench/profile_vllm.py`, `bench/report_profile_gap.py`, `tests/test_profile_gap.py`. Change no other file. Do not commit. Do not start any Modal run. Read first: `bench/modal_race_batch.py`, `bench/race_vllm_batch.py`, `bench/modal_batch.py`, `bench/modal_probe_attention.py`, `batch.py`, `grouped.py`, `bench/profile_decoder.py`.

## Workload, the same for both engines

- 128 slots, 128 requests: the 48 prompts repeated with `_cycle_prompts`. No end token (`ignore_eos` in vLLM, an empty eos set in ours), so all 128 rows stay active.
- Unprofiled step time: run the whole batch with 64 and with 128 new tokens, three times each after a warm-up. Step time = (median time of 128 minus median time of 64) / 64. Prompt reading cancels out.
- Profiled steps: 20 consecutive decode steps with all 128 rows active, well after the prompts are read.

## Ours (`modal_profile_gap.py`, one H100, same image and options as `race` in `modal_race_batch.py`)

- `load_and_warm_batch(..., warm_prefill=True, grouped=True)`, then `generate_batch(..., batch_prefill=True)` for the unprofiled time.
- Trace "ours-compiled": 20 rounds of the compiled plain step with what a plain round does in `generate_batch` (build the input tensor, step, argmax, `tolist`). Use `torch.profiler` with CPU and CUDA activities. Rows must hold real cached prompts, as `_fill_rows` leaves them.
- Trace "ours-eager": the same 20 rounds without compiling, to see which PyTorch operations the kernels belong to.
- Both engines run in one container, vLLM first in its own environment through a subprocess, as in `race`. If one part fails, save the rest and raise at the end.
- Raw traces go to `DATA / "traces" / run_id` (gzip) and stay on the volume. The results folder gets one small JSON per part.

## vLLM (`profile_vllm.py`, runs in vLLM's environment)

- The same `LLM(...)` options as `race_vllm_batch.py`, plus `profiler_config=dict(profiler="torch", torch_profiler_dir=<absolute path>, torch_profiler_with_stack=False)`.
- Unprofiled times first. Then `llm.start_profile(delay_iterations=..., max_iterations=20)`, one `generate` with 128 new tokens, `llm.stop_profile()`. Choose the delay so that all prompts are read by then, and write it down.
- Save the vLLM version, the torch version, the GPU name and the attention backend if it can be read from the config.

## Analysis (pure functions in `report_profile_gap.py`, used inside the container and in the tests)

`analyse(events, steps)` takes the Chrome trace events (kernels are `cat == "kernel"`, copies `gpu_memcpy` and `gpu_memset`) and returns, per step:
- `span_ms`: from the start of the first to the end of the last GPU event, divided by `steps`.
- `busy_ms`: the union of the GPU intervals. Overlaps must not count twice. `idle_ms` is the rest.
- `kernels`: GPU events per step.
- `groups`: time per group by kernel name: `matmul` (gemm, gemv, dot), `attention` (flash, scaled_dot, sdpa), `softmax`, `copy` (memcpy, memset, copy, scatter, index, gather), `other`.
- `top`: the 25 kernel names with the most time: name (first 160 characters), ms per step, calls per step.
- `ops` when the events allow it: time per PyTorch operation. Link a kernel to its `cpu_op` by `args["External id"]`. Leave it out when there is no link.
If a trace holds a different number of steps than asked, say so in the result. Do not guess.

`report_profile_gap.py <folder> [--out profile_gap_summary.json]` prints a table with vLLM, ours-compiled and ours-eager side by side: unprofiled step time, span, busy, idle, kernels, groups, then the top 12 kernels of each. It writes the summary to `RESULTS`.

Entrypoint: `main(slots=128)` with the run folder prefix `profile-gap`.

## Tests

- `analyse` on a small hand-made event list: overlapping kernels, an idle gap, each group, `ops` with and without links.
- The step time formula by hand.
- The report runs on a hand-made folder, also with one part missing.

Keep it small and in the style of the repo. No new dependencies.

## Done when

- `uv run pytest -q tests/test_profile_gap.py tests/test_race_batch.py` exits 0.
- `uv run python -m py_compile bench/modal_profile_gap.py bench/profile_vllm.py bench/report_profile_gap.py` exits 0.
- `git status --short` shows only the new files and this brief.
- Break test: count overlapping kernels twice, see the new test fail, then put it back.

Do not stop to ask for approval. Deliver the finished file.
