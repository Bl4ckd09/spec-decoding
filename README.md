# Speculative decoding from scratch

A speculative decoder in PyTorch, built from the algorithm up and measured against plain decoding, llama.cpp and vLLM. A small draft model guesses the next few tokens and the large model checks them all in one step. When the guesses are right, you get several tokens for about the price of one.

**It makes Qwen3-8B 2.75x faster for one request on an L4 GPU. The gain shrinks as more requests run at once, to 1.04x with 128 on an H100.**

## Main results

| Test | Speed | Against plain decoding |
|---|---|---|
| One request, L4 | 43.5 tok/s | 2.75x |
| One request, L4, 4-bit model | 76.6 tok/s | 2.70x |
| One code edit, L4, DSpark and copying from the prompt | 147 tok/s | 10x |
| 16 requests at once, L4 | 417 tok/s | 1.90x |
| 64 requests at once, H100 | 9,815 tok/s | 1.41x |
| 128 requests at once, H100 | 11,832 tok/s | 1.04x |

All rows use Qwen3-8B with greedy decoding and a trained [DSpark](docs/one-request.md#dspark-draft) draft. It proposes 7 tokens per round, or 3 in the two H100 rows. Rows with one request leave out prompt reading, and the others include it. Plain decoding is compiled too and uses the same batching. The two H100 rows compare the best setting of each for [reading new prompts in groups](docs/many-requests.md#reading-more-prompts-at-a-time), which is not the default.

## What I learned

- **Guess less when the GPU is busy.** With many requests at once, checking wrong guesses costs almost as much time as the right ones save. In vLLM with 128 requests, 7 guesses per round make DSpark slower than plain decoding (0.85x), and 3 guesses make it faster (1.14x). In this repo 3 guesses are also best there. They beat 7 on the L4 with 32 requests and on the A100 with 64 as well. [Fewer guesses](docs/many-requests.md#fewer-guesses-on-the-l4-and-a100)
- **Measure against a fair baseline.** DSpark's lead with 64 requests was 1.8x until I fixed slow code that hurt plain decoding more. That cut it to 1.27x. The last fix came from a profile, which showed the compiled code copying its whole cache in every step. [Cache fix](docs/many-requests.md#writing-to-the-cache-in-place)
- **Read new prompts in groups.** Waiting until 8 of 64 slots are free, then reading 8 prompts together, makes DSpark 18% faster on an H100 with a full queue. Its lead over plain decoding is then 1.41x. With 128 slots plain decoding gains almost as much, so the lead stays small. [Prompt groups](docs/many-requests.md#reading-more-prompts-at-a-time)
- **For code edits, copying from the prompt needs no draft model.** Qwen2.5-Coder-32B runs 5.4x faster that way and solves the same 35 of 47 edits. With many edits at once, copy 8 tokens and not 32. [Copying](docs/copying.md)
- **More tokens per second did not mean faster answers.** The 4-bit model took about as long per coding answer as the full one, because it writes more. [4-bit](docs/4-bit.md#whole-answer-time)
- **Greedy output is close to plain decoding, but not identical.** Many answers differ at some point. Where I checked, the two best tokens were nearly tied there, which fits rounding in bf16. [Correctness](docs/one-request.md#correctness)

## Use vLLM for real work

On the same H100, with the same models and the same draft or copying rule, vLLM 0.36.0 is faster, by about 1.3x with many requests.

| Requests at once | This repo, best | vLLM, best |
|---|---|---|
| 1 (code edits, 32B model, copying) | 194 tok/s | 210 tok/s |
| 64 (Qwen3-8B) | 9,815 tok/s | 12,916 tok/s |
| 128 (Qwen3-8B) | 11,832 tok/s | 15,874 tok/s |

With 64 and 128 requests both use DSpark with 3 guesses per round, and the two engines ran in separate containers. This repo is for reading and learning how the parts work. Details are in [vLLM with many requests](docs/many-requests.md#vllm-with-many-requests) and [the race with one request](docs/copying.md#race-against-vllm).

## Read more

| Page | What is in it |
|---|---|
| [One request at a time](docs/one-request.md) | Repeated runs, the three kinds of draft, llama.cpp, why the first version was slow, correctness and limits |
| [Many requests](docs/many-requests.md) | Batching on the L4, A100 and H100, random arrivals and the vLLM race |
| [Copying from the prompt](docs/copying.md) | Code edits with and without a draft model |
| [4-bit model](docs/4-bit.md) | Speed, answer quality and whole-answer time |
| [Running the benchmarks](docs/running.md) | Every command, with run times |

## Try it

You need [uv](https://docs.astral.sh/uv/). The tests run on a laptop with tiny models. The benchmarks need a [Modal](https://modal.com) account and cost money.

    uv run pytest -q
    uv run modal run bench/modal_app.py::smoke

| Path | What is in it |
|---|---|
| `specdec.py` | The algorithm (Algorithm 1 of [arXiv 2211.17192](https://arxiv.org/abs/2211.17192)) |
| `dflash.py`, `dspark.py`, `lookup.py` | The two trained drafts, and copying |
| `batch.py`, `int4.py`, `grouped.py` | Batching, 4-bit and faster attention |
| `bench/`, `tests/`, `results/` | Benchmarks and reports, tests, raw results |
| `docs/briefs/` | The task briefs each part was built from |

## Licence

MIT, see [LICENSE](LICENSE). The Qwen models (Apache 2.0) and the DFlash weights (MIT) have their own licences. The DSpark weights page lists none. `bench/edits.json` and `bench/edits_tests.json` hold problems and tests from CanItEdit (MIT).
