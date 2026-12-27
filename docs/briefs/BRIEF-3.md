# Profile task. Work only in ~/spec-decoding. Add `profile_decoder.py`. Do not change existing files.
Question: why does each extra draft token cost about 35 ms with both Qwen3-0.6B and Qwen3-1.7B drafts on the L4, when a Qwen3-8B step takes 66 ms?
Build a Modal app `spec-decoding-profile` that reuses image, volume and path helpers from modal_app.py (check that importing it inside the container works, add the needed local python sources and prompts file if required). GPU L4, retries 0, timeout 900. Do not call prepare(), the weights are on the volume.
One function `profile(cpu_label)`, run with two CPU settings through `.with_options(cpu=...)` or two decorated functions: Modal default CPU (as in the sweep) and cpu=8. Record os.cpu_count, torch.get_num_threads and the CPU model name. Load all three models once in bf16 with sdpa. Fixed 64-token prompt (tokenise any text), warm up first, 60 repeats, report median and p90 in ms.
For each model measure one-token cached forward:
 - `dispatch_ms`: time until the forward call returns, with no cuda sync after it (sync before the start)
 - `wall_ms`: same call including torch.cuda.synchronize()
 - `gpu_busy_ms`: total GPU kernel time per forward from torch.profiler (CUDA activity), from a separate short run of 10 forwards, plus number of kernels per forward
 Crop the cache back after each forward so its length is constant.
For the target also measure 3, 5 and 9 token forwards.
Also measure, for one draft step at temperature 0, the parts outside the forward: `_prob`, argmax, crop, and accept(), each synced.
Finally run generate_spec for both drafts at K=2 and K=8 plus generate_plain, 1 prompt, 64 tokens, temperature 0, and report seconds per round.
The whole GPU function should take about 2 minutes after loading. Save JSON to local `results/profile.json` with one entry per CPU setting, from the local entrypoint, and print a compact table.
Do NOT run modal commands. No commits. No em dashes or semicolons in prose and comments.
Done: `uv run python -m py_compile profile_decoder.py` exits 0 and `uv run python -c "import profile_decoder"` exits 0.
Do not stop to ask for approval. Deliver the finished file.
