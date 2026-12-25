# Speculative decoding from scratch

One-file speculative decoder (`specdec.py`, Algorithm 1 of arXiv 2211.17192), compared with llama.cpp on the same weights.

**Best result: 2.0x plain decoding speed on one L4 (30.6 against 15.3 tok/s), with a 0.6B draft and K=4.** Against plain decoding that is also compiled, the gain is 1.92x. llama.cpp runs the same models at 30.7 tok/s, 1.83x its own plain speed. The first version of this decoder only reached 1.07x, and [the profile](#why-the-first-version-was-slow) shows why.

Setup: Qwen3-8B target, Qwen3-0.6B and Qwen3-1.7B drafts, bf16, one Modal L4, 16 prompts (8 code, 8 chat), 128 new tokens, measured 2026-12-25. Speed is decode only. Each baseline is the mean of a run before and a run after the sweep, which differed by at most 0.4%.

![Speed against K for each system](results/fast_chart.png)

## Results at temperature 0, compiled

| Draft | K | Speed | Against eager plain | Against compiled plain | Accepted |
|---|---|---|---|---|---|
| 0.6B | 2 | 27.3 tok/s | 1.78x | 1.71x | 62% |
| 0.6B | 4 | **30.6 tok/s** | **2.00x** | **1.92x** | 48% |
| 0.6B | 6 | 29.4 tok/s | 1.92x | 1.85x | 37% |
| 0.6B | 8 | 28.0 tok/s | 1.83x | 1.76x | 30% |
| 1.7B | 2 | 23.9 tok/s | 1.57x | 1.51x | 71% |
| 1.7B | 4 | 25.3 tok/s | 1.67x | 1.60x | 59% |
| 1.7B | 6 | 23.9 tok/s | 1.57x | 1.51x | 48% |
| 1.7B | 8 | 22.0 tok/s | 1.45x | 1.39x | 41% |

Baselines: eager plain 15.2 to 15.3 tok/s, compiled plain 15.8 to 15.9 tok/s. With the 0.6B draft at K=4, code runs 2.22x and chat 1.70x as fast as compiled plain decoding.

What changed from the first version:

- A static cache and `torch.compile` with CUDA graphs. One 0.6B draft step fell from 37.5 ms to 7.9 ms.
- Short target checks are padded to 9 tokens, so the target needs two compiled lengths in place of one per K.
- Compiling takes about 10 minutes at startup. The speeds above leave that out.

I also tried to stop drafting when the draft model is unsure (`min_confidence`). With the 0.6B draft it raised K=8 from 28.0 to 29.1 tok/s at a threshold of 0.5, and a fixed K=4 stayed faster. llama.cpp showed the same pattern with its own setting.

## First version, eager

![First version: speedup against K and acceptance](results/chart.png)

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

### What it showed

- Acceptance matches llama.cpp within 3 points, so the algorithm behaves the same. The speed does not.
- In the first version each extra draft token adds about 35 ms to a round, for both drafts. A plain target step takes 66 ms. The profile below shows that most of the draft time is Python and dispatch overhead.
- With that overhead the draft with better acceptance wins (1.7B). In llama.cpp, and in the compiled version, the smaller draft wins, although it is accepted less often.
- Code gains more than chat. llama.cpp with the 0.6B draft at K=4 reaches 2.12x on code and 1.60x on chat.

## Why the first version was slow

`profile_decoder.py` times one cached forward pass of one token on the L4 (median of 60):

| Model | Wall time | GPU busy | GPU idle |
|---|---|---|---|
| Qwen3-0.6B | 49.0 ms | 7.8 ms | 84% |
| Qwen3-1.7B | 49.9 ms | 16.6 ms | 67% |
| Qwen3-8B | 65.9 ms | 62.5 ms | 5% |

Both drafts have 28 layers and launch the same 1,588 GPU kernels per token. The CPU needs about 48 ms to launch them, so a smaller draft saves almost nothing. The 8B target keeps the GPU busy, so the same overhead is mostly hidden.

- A container with 8 CPU cores gave the same times. That fits launch work that runs on one thread.
- The other steps in the decoder (probabilities, argmax, cache trim, accept) add up to about 1.1 ms per call. The cost is in the Transformers forward pass.
- The profile container was slower than the sweep one. There an extra draft token cost about 40 to 45 ms, against 35 ms in the sweep.

The compiled version removes most of these launches.

## Correctness

- On toy models, sampled output matches the exact target distribution. An always-accept rule and a wrong resample rule both fail the same test.
- On a tiny float32 Qwen3, greedy speculative output equals plain output.
- On the L4 in bf16, 82 of 128 greedy outputs differ from plain at some point. At each first difference the target's top two logits were at most 0.25 apart, and 52 of the 82 were exact ties. This fits bf16 rounding that changes with batch shape. llama.cpp differed in 4 of 128.
- In the compiled run, 72 of 128 fixed-K outputs differ from compiled plain decoding. I did not log the logit gaps for that run. Acceptance is within 1 point of llama.cpp at K=4.
- With early stop, sampled output still matches the exact target distribution on toy models. A stop rule that looks at the sampled token fails that test.

## Limits

16 prompts, one GPU type, one run per setting, batch size 1. The compiled sweep covers temperature 0 only. Not run on an RTX 4070. Its 12 GB cannot hold the bf16 8B target.

## Run

    uv run pytest -q
    uv run modal run modal_app.py::smoke
    uv run modal run modal_app.py::main     # about 51 min, about $1.20
    uv run python report.py
    uv run modal run profile_decoder.py     # about 5 min
    uv run modal run modal_fast.py::main    # about 41 min
    uv run python report_fast.py results/<fast run folder>

## Licence

MIT, see [LICENSE](LICENSE). The Qwen3 models have their own licence (Apache 2.0).
