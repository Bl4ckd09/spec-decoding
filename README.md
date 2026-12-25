# Speculative decoding from scratch

One-file speculative decoder (`specdec.py`, Algorithm 1 of arXiv 2211.17192), compared with llama.cpp on the same weights.

Setup: Qwen3-8B target, Qwen3-0.6B and Qwen3-1.7B drafts, bf16, one Modal L4, 16 prompts (8 code, 8 chat), 128 new tokens, measured 2026-12-25. Speed is decode only. Each baseline is the mean of a run before and a run after the sweep, which differed by at most 0.4%.

![Speedup against K and acceptance](results/chart.png)

## Results at temperature 0

| Draft | K | Ours, speedup | Ours, accepted | llama.cpp, speedup | llama.cpp, accepted |
|---|---|---|---|---|---|
| 0.6B | 2 | 0.98x | 61% | 1.62x | 62% |
| 0.6B | 4 | 0.83x | 46% | **1.82x** | 48% |
| 0.6B | 6 | 0.70x | 35% | 1.76x | 37% |
| 0.6B | 8 | 0.61x | 30% | 1.67x | 30% |
| 1.7B | 2 | **1.07x** | 71% | 1.32x | 71% |
| 1.7B | 4 | 0.99x | 58% | 1.44x | 60% |
| 1.7B | 6 | 0.87x | 48% | 1.38x | 49% |
| 1.7B | 8 | 0.77x | 41% | 1.28x | 41% |

Baselines: ours 15.1 to 15.2 tok/s, llama.cpp 16.8 tok/s. Our results at temperature 0.8 are within 0.03x of these.

## What it shows

- Acceptance matches llama.cpp within 3 points, so the algorithm behaves the same. The speed does not.
- In our decoder each extra draft token adds about 35 ms to a round, for both drafts. A plain target step takes 66 ms. The cost does not depend on draft size, which points to per-call overhead in the Python and Transformers loop. We did not profile it.
- With that overhead the draft with better acceptance wins (1.7B). In llama.cpp the smaller draft wins, although it is accepted less often.
- Code gains more than chat. llama.cpp with the 0.6B draft at K=4 reaches 2.12x on code and 1.60x on chat.

## Correctness

- On toy models, sampled output matches the exact target distribution. An always-accept rule and a wrong resample rule both fail the same test.
- On a tiny float32 Qwen3, greedy speculative output equals plain output.
- On the L4 in bf16, 82 of 128 greedy outputs differ from plain at some point. At each first difference the target's top two logits were at most 0.25 apart, and 52 of the 82 were exact ties. This fits bf16 rounding that changes with batch shape. llama.cpp differed in 4 of 128.

## Limits

16 prompts, one GPU type, one run per setting, batch size 1. Not run on an RTX 4070. Its 12 GB cannot hold the bf16 8B target.

## Run

    uv run pytest -q
    uv run modal run modal_app.py::smoke
    uv run modal run modal_app.py::main     # about 51 min, about $1.20
    uv run python report.py
