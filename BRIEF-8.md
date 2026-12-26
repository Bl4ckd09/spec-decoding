# Brief 8: time one 4-bit target check on the L4

Write one new file, `probe_int4.py`. Change no other file. This is a go/no-go timing test, not the integration.

## Behaviour
- A Modal app `spec-decoding-int4-probe`. Image: `hf_image.pip_install("torchao==0.12.0")` does not work after `add_local_python_source`, so build a fresh image from `modal_app.base` with `torch==2.7.1`, `accelerate==1.8.1`, `*HF_PINS`, `torchao==0.12.0`, then `add_local_python_source("modal_app", "modal_fast", "specdec", "dflash")` and `add_local_file(ROOT / "prompts.json", PROMPTS)`.
- One GPU function using `gpu_options` (L4, timeout 2400). It reads the target already on the volume (`_hf_path(TARGET)`, `local_files_only=True`) and encodes the 16 prompts with `_encode(_prompts(8))`. No downloads, no draft model.
- Variants, in this order: `bf16`, `int4-g32`, `int4-g128`. For each: load Qwen3-8B in bf16 on cuda (sdpa) as `modal_dspark.py` does. For int4 call `torchao.quantization.quantize_(model, Int4WeightOnlyConfig(group_size=g, set_inductor_config=False), filter_fn)` where the filter takes `nn.Linear` except `lm_head`. Print the count of quantised layers and raise if it is not 252 (36 layers x 7).
- Then build `DFlashTarget(model, layer_ids, 512, compile=True, block_size=8)` with `layer_ids` from the DSpark `config.json` on the volume. The path is `DATA / "hf" / "dspark_qwen3_8b_block7" / "03326e5043815da1f81b109078b2889737c26017"`, key `target_layer_ids`.
- Use `torch.no_grad()`, not `inference_mode`, because quantised tensor subclasses can fail under inference mode. Quantise under no_grad too.
- Use prompt 0 as `modal_dspark.py` does: prefix is all but the last 8 tokens, block is the last 8. Warm `forward(block[:1])` and `verify(block)` with 3 calls each and `_graph_guards` from `modal_fast`. Then take 60 timed repeats of each, with `torch.cuda.synchronize()` around the call and `check_graphs()` after. Crop to the prefix before every call. Report median, p10 and p90 in ms.
- Agreement with bf16: for each of the 16 prompts run an eager full forward over the prompt ids followed by the bf16 model's own 64 greedy tokens, and store the argmax at each of the 64 generated positions. Make those 64 tokens once, in the bf16 variant, with `specdec.generate_plain` on the compiled target. Each variant, bf16 included, reports the percentage of positions whose argmax equals the bf16 greedy token. bf16 is the noise floor.
- Per variant record: weight memory (`torch.cuda.memory_allocated()` after load and quantise, minus the value before load), peak memory during timing, load seconds, quantise seconds, compile/warm-up seconds.
- Free each model fully before the next one: delete, `gc.collect()`, `torch._dynamo.reset()`, `torch.cuda.empty_cache()`.
- If one int4 variant raises, record the error text and traceback for it and go on. If bf16 raises, fail the run.
- Return the list of dicts and print each as one JSON line as soon as it is ready. The local entrypoint `main` writes them to `results/int4-probe-<UTC stamp>.json` and prints a short table.

## Constraints
- Reuse `modal_app`, `modal_fast`, `specdec`, `dflash`. Smallest file that works, about 120 lines.
- Imports of torch, torchao and transformers stay inside the GPU function.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria
1. `uv run python -m py_compile probe_int4.py` exits 0.
2. `uv run python -c "import probe_int4"` exits 0.
3. `uv run pytest -q` exits 0.
4. `git status --short` shows only `probe_int4.py` and `BRIEF-8.md`.

Do not stop to ask for approval. Deliver the finished file.
