# 4-bit target

[Back to the README](../README.md)

**With a 4-bit target the same setup reaches 76.6 tok/s**, 2.70x compiled 4-bit plain decoding. With greedy decoding I found no clear loss in answer quality. On 1,319 GSM8K maths questions the 4-bit model got 93.9% right, against 93.4% for bf16. On 591 Python problems it passed 80.4% against 80.5%. It did pass fewer problems when asked for only the code. An earlier version of this page said the 4-bit model answers slightly worse, see the [correction](#answer-quality).

Faster tokens did not mean faster answers. On 300 coding problems with normal prompts, the 4-bit target took about as long per answer as bf16, because it writes more. Asking for only the code cut the bf16 time by about half with no drop in problems passed. See [whole-answer time](#whole-answer-time).

`int4.py` quantises the target's linear layers to 4-bit with torchao (weight only, groups of 32). The output head and the draft stay in bf16. Same 48 prompts, three runs, K=7, temperature 0.

| Prompts | Compiled 4-bit plain | DSpark | Speedup | Accepted |
|---|---|---|---|---|
| All 48 | 28.4 tok/s | **76.6 tok/s** | **2.70x** (2.59 to 2.81) | 38% |
| Code | 28.4 tok/s | 90.2 tok/s | 3.17x (2.98 to 3.38) | 47% |
| Chat | 28.4 tok/s | 66.4 tok/s | 2.35x (2.22 to 2.47) | 31% |

`bench/probe_int4.py` times one check of 8 tokens and compares next-token choices with bf16 over 1,024 positions:

| Target | Time per check | Same next token as bf16 | Weights |
|---|---|---|---|
| bf16 | 67.9 ms | 99.1% | 16.4 GB |
| 4-bit, groups of 32 | 35.7 ms | 91.0% | 6.8 GB |
| 4-bit, groups of 32, HQQ | 38.8 ms | 92.1% | 6.8 GB |
| 4-bit, groups of 128 | 33.2 ms | 88.2% | 6.1 GB |

- Speculative decoding follows the 4-bit model, so its output is the 4-bit model's output and not the bf16 one. All 48 plain outputs differ from bf16 somewhere in 128 tokens.
- 22 of 48 DSpark outputs differ from compiled 4-bit plain decoding. In a separate run on 16 prompts, the top two logits were at most 0.25 apart at each first difference.
- Compiled 4-bit plain speed varied from 27.3 to 29.0 tok/s between containers. The intervals cover prompts only, so the true range is a little wider.
- I leave out the ratio to eager 4-bit plain decoding (6.1x). That baseline runs at 12.5 tok/s, slower than eager bf16, so it would flatter the result.
- Peak GPU memory was 9.2 GB.
- HQQ was run in its own container and gained too little to use.
- I have not run llama.cpp with a 4-bit target.

## Answer quality

Both targets answered the full GSM8K test set with greedy plain decoding, measured 2026-12-27.

| Target | Correct | Accuracy | 95% interval | Right where the other was wrong |
|---|---|---|---|---|
| bf16 | 1,232 of 1,319 | 93.4% | 91.9% to 94.6% | 25 |
| 4-bit, groups of 32 | 1,238 of 1,319 | 93.9% | 92.4% to 95.0% | 31 |

- The 4-bit target is 0.5 points higher, which could be chance (95% interval -0.7 to 1.6 points, exact McNemar p = 0.50).
- I measured the targets without a draft, because speculative decoding is built to keep the target's output.
- Answers ran in batches on an A10 with thinking mode off. Eight 4-bit answers and one bf16 answer were still cut off at 1,536 tokens.
- GSM8K is school maths. Code is tested below. Chat quality is not tested.
- `bench/modal_quality.py` runs this and `bench/report_quality.py` scores the saved answers.

**Correction, 2026-12-28:** the first version of this test and of the code quality test sampled its answers at temperature 1, although this page called them greedy. Transformers 4.57.6 had put the model's own `do_sample=True` back on. I fixed the script and ran both tests again, and every saved answer now records that sampling was off. The old, sampled scores were:

| Test | bf16 | 4-bit, groups of 32 | Difference in points |
|---|---|---|---|
| GSM8K, 1,319 | 94.4% | 92.7% | -1.7 (p = 0.004) |
| Python, 591 | 80.7% | 78.5% | -2.2 (p = 0.14) |

Sampling may hurt the 4-bit target more than bf16, but I have one sampled run per target and have not tested that. The speed tests, the whole-answer times and the copying test use this repo's own decoder and were not affected.

## Code quality

Both targets wrote Python for HumanEval and sanitized MBPP with greedy plain decoding, measured 2026-12-27. A problem counts as passed when the code passes all of the dataset's tests. The older sampled scores are in the correction above.

| Problems | bf16 | 4-bit, groups of 32 | Difference in points (95% interval) |
|---|---|---|---|
| All 591 | 476 (80.5%) | 475 (80.4%) | -0.2 (-2.9 to 2.5) |
| HumanEval, 164 | 139 (84.8%) | 138 (84.1%) | -0.6 (-5.5 to 4.3) |
| MBPP, 427 | 337 (78.9%) | 337 (78.9%) | 0.0 (-3.3 to 3.0) |

- The targets passed almost the same number of problems (exact McNemar p = 1.0), but not the same ones. bf16 alone passed 33 and 4-bit alone passed 32. A real loss of up to about 3 points is still possible.
- The 4-bit target wrote longer answers, 276 tokens on average against 164. Most of the extra is on MBPP (293 against 148). The next section shows what that does to the time per answer. On GSM8K its answers were 4% longer.
- Nine 4-bit answers and one bf16 answer were cut off at the token limit.
- All 591 reference solutions pass the same scorer.
- MBPP prompts include the tests, so the model sees them.
- The generated code runs in Modal containers with no network access.
- `bench/modal_code_quality.py` runs this and `bench/report_code_quality.py` makes the table.

## Whole-answer time

This test times each answer from the prompt to the end token, on 300 of the Python problems (83 HumanEval, 217 MBPP). Both targets use DSpark at K=7 on an L4, one answer at a time, measured 2026-12-27. The code-only prompt adds "Return only the code block, with no explanation."

| Prompt | Target | Mean time | Mean length | Speed | Passed |
|---|---|---|---|---|---|
| Normal | bf16 | 2.63 s | 167 tokens | 66 tok/s | 241 (80.3%) |
| Normal | 4-bit, groups of 32 | 2.77 s | 269 tokens | 107 tok/s | 237 (79.0%) |
| Code only | bf16 | 1.26 s | 80 tokens | 70 tok/s | 242 (80.7%) |
| Code only | 4-bit, groups of 32 | **0.99 s** | 83 tokens | 118 tok/s | 225 (75.0%) |

- With normal prompts the 4-bit target took 1.05x the bf16 time (95% interval 0.98x to 1.14x). It was quicker on HumanEval (0.80x) and slower on MBPP (1.16x).
- With code-only prompts it took 0.79x the bf16 time (0.76x to 0.82x), but passed 17 fewer problems (exact McNemar p = 0.002).
- The code-only prompt cut the bf16 time to 0.48x (0.43x to 0.53x).
- For short coding tasks I would use bf16 with the code-only prompt, if the GPU has room for it.
- Times include reading the prompt, which is not compiled. Compiling at startup is left out. Speed is decode only.
- I left out one MBPP problem because its prompt is too long for the 1,536-token cache. Seven answers with normal prompts, six of them 4-bit, were cut off at 1,024 tokens.
- Each target ran once.
- `bench/modal_answer_time.py` runs this and `bench/report_answer_time.py` makes the table.
