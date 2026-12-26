# Brief 11: does the 4-bit target answer worse than bf16?

Score Qwen3-8B on the full GSM8K test set (1,319 questions) in bf16 and in the 4-bit form from `int4.py`. Speculative decoding follows the target model, so plain batched generation measures the quality of both.

## Files
1. `modal_quality.py`, app `spec-decoding-quality`.
   - Reuse from `modal_app`: `volume`, `gpu_options`, `_hf_path`, `TARGET`, `base`, `HF_PINS`, `_save`, `_download_results`. Reuse `int4_image` from `modal_dspark` for BOTH precisions, so the software is the same. Add the local sources that the imports need. No build step may follow `add_local_*`.
   - Dataset: https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl , sha256 pinned in the code: 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14 . Download inside the GPU function with urllib, check the hash, raise if it differs. Do not add the dataset to the repo.
   - Prompt: the question, a newline, then `Please reason step by step, and put your final answer within \boxed{}.` as one user message with `enable_thinking=False` and the generation prompt.
   - Generation: greedy (`do_sample=False`, sampling fields unset), batch 32, left padding with an attention mask, `max_new_tokens=640`, sdpa, dynamic cache, no compile, `torch.inference_mode()`. Sort by prompt length (ties by index) so both precisions use the same batches. On CUDA out of memory, fail. Never change the batch size silently.
   - Row per question: index, gold, prediction, correct, generated token count, truncated (no EOS within 640), the full text, precision.
   - Save partial rows with `_save` every 5 batches and at the end. Print progress with elapsed seconds.
   - One GPU function call per precision, both precisions in parallel, function `timeout=3000`, `retries=0`, at most 2 containers.
   - Entrypoint `main(limit: int = 0, precisions: str = "bf16,int4-g32")`. `limit` takes the first n questions, 0 means all. Results go to `results/quality-<stamp>-<id>/<precision>...json`. If one precision fails, still download the other, then raise.
2. `report_quality.py <folder>`, no torch import, answer parsing included here and imported by `modal_quality.py`:
   - `extract_answer(text)`: content of the last `\boxed{...}` (nested braces allowed), else the last number in the text. Parse to `Decimal`: strip $, commas, %, spaces, units, `\text{...}`, `\\$`, `\!`, and handle `\frac{a}{b}` and a/b. Equality is numeric. Return None if nothing parses. Gold is the number after `####`.
   - Report re-scores from the stored text. It prints and saves `results/quality_summary.json`: per precision accuracy with a 95% Wilson interval, truncated count, unparsed count, mean tokens. Paired: both right, only bf16 right, only 4-bit right, both wrong, accuracy difference in points (4-bit minus bf16) with a 95% paired interval from 10,000 bootstrap resamples over questions (fixed seed, numpy), and the exact two-sided McNemar p-value (math.comb, no scipy). Raise if the two question sets differ.

## Constraints
- Smallest diff that works. Do not change existing files. No new local dependency.
- No Modal commands. No git commits or pushes. No secrets, workspace names or absolute home paths.

## Done criteria
1. `uv run pytest -q` exits 0, with a new `test_quality.py`: answer parsing cases (`\boxed{1,234}`, `\boxed{\$18.00}` equals 18, `\boxed{\frac{1}{2}}`, nested `\text{}`, two boxes takes the last, no box, negative, nothing found), exact McNemar against a hand-computed value, paired interval contains the point value, mismatched question sets raise.
2. `uv run python -m py_compile *.py` exits 0. `uv run python -c "import modal_quality, report_quality"` exits 0.

## Break test
Make `extract_answer` take the first box. The two-box test must fail. Revert.

Do not stop to ask for approval. Deliver the finished files.

## Changed after this brief

The full run used an A10 and two passes: 512 new tokens at batch 32, then 1,536 at batch 16 for the answers that were cut off.
