# Several requests at once

[Back to the README](../README.md)

**On one L4 the bf16 decoder reaches 417 tok/s in total with 16 requests at once and 590 with 32**, 1.90x and 1.55x plain decoding with the same batching. The run with 32 uses 3 guesses per round, the one with 16 uses 7. The 4-bit target is faster for one request, but with 8 or more it falls behind bf16 and speculation stops helping. See [several requests at once](#several-requests-at-once).

**On one H100 it reaches 11,832 tok/s in total with 128 requests at once and 3 guesses per round**, only 1.04x plain decoding at its best. With 64 at once it reaches 9,815 tok/s, 1.41x plain. Both need a full queue and [larger prompt groups](#reading-more-prompts-at-a-time), which are not the default. With 7 guesses and 128 requests it is slower than plain decoding (0.86x). An earlier version of this page gave a lead of 1.8x with 64. Much of that lead came from slow code that cost plain decoding more. See [writing to the cache in place](#writing-to-the-cache-in-place) and [fewer guesses in this decoder](#fewer-guesses-in-this-decoder). On the A100 with 64 requests DSpark is also slower than plain decoding with 7 guesses (0.92x) and faster with 3 (1.11x). See [fewer guesses on the L4 and A100](#fewer-guesses-on-the-l4-and-a100).

**vLLM is about 1.3x faster with many requests at once.** On the same H100 with the same model and draft weights, vLLM 0.36.0 reaches 12,916 tok/s with 64 requests at once against 9,815 here, and 15,874 against 11,832 with 128, all with DSpark and 3 guesses per round. Use vLLM for real work. With 7 guesses and 128 requests DSpark makes vLLM slower than plain decoding. See [vLLM with many requests](#vllm-with-many-requests) and [fewer guesses](#fewer-guesses-in-vllm).

**When requests arrive at random times, full answers come 3.1x sooner than with plain decoding** (3.1 s against 9.5 s at 0.4 requests per second on an L4). Both use smaller batches when few requests are active, and the faster attention. See [arrivals with the faster attention](#arrivals-with-the-faster-attention).

`batch.py` decodes several prompts together. Each request accepts its own number of draft tokens, and when an answer ends its slot takes the next prompt. Same 48 prompts as in the [repeated runs](one-request.md#repeated-runs), all queued at the start, bf16, K=7, temperature 0, measured 2026-12-27.

## Current speeds on the L4 and A100

Measured 2026-12-30 with everything that came later on this page: [faster attention](#faster-attention-with-many-requests), prompts read in groups, a cache of 184 tokens per request, one transfer per round and [cache writes in place](#writing-to-the-cache-in-place).

| GPU | Requests at once | Queue | Plain, total | DSpark, total | Speedup | DSpark, GPU cost per 1M tokens |
|---|---|---|---|---|---|---|
| L4 | 1 | 48 | 15.9 tok/s | 43.3 tok/s | 2.73x | $4.75 |
| L4 | 4 | 48 | 60.6 tok/s | 144.7 tok/s | 2.39x | $1.42 |
| L4 | 8 | 48 | 117.9 tok/s | 247.1 tok/s | 2.10x | $0.83 |
| L4 | 16 | 192 | 219.7 tok/s | 417.3 tok/s | 1.90x | $0.49 |
| L4 | 32 | 384 | 378 tok/s | **521 tok/s** | 1.38x | **$0.39** |
| A100 | 1 | 48 | 71 tok/s | 201 tok/s | 2.84x | $3.02 |
| A100 | 16 | 192 | 1,035 tok/s | 1,856 tok/s | 1.79x | $0.33 |
| A100 | 64 | 768 | **3,237 tok/s** | 3,007 tok/s | 0.93x | $0.20 |

- **The more requests at once, the less DSpark helps.** With 64 on the A100 it is slower than plain decoding, which costs $0.19 per 1M tokens there. All rows use 7 guesses per round. With 32 requests on the L4 and 64 on the A100, [3 guesses are faster](#fewer-guesses-on-the-l4-and-a100).
- Compared with the first versions below, DSpark is 1.6x faster on the L4 with 16 requests and 2.8x on the A100 with 64. Plain decoding gained more at most sizes, so DSpark's lead is mostly smaller. The A100 row with 64 also has a longer queue than before (768 requests, was 192).
- The cache writes were the last change. Against the run of 2026-12-29 without them, plain decoding on the A100 with 64 requests gained most (26%). DSpark on the L4 with 32 requests came out 1% slower. I do not know why, and the runs used different containers.
- Up to 61% of the answers in a setting changed against that run. All of them first differ [at a near tie](#writing-to-the-cache-in-place). I did not score quality.
- With 32 requests the L4 used to run out of memory. It now peaks at 19.9 GB.
- The cost uses Modal's list price of 2026-12-27 for the GPU alone and assumes a full queue.
- Each setting ran twice in one container, with the same DSpark tokens and speeds within 1%. DSpark and plain decoding differ on 52% to 66% of the answers. At each first difference the top two logits were at most 0.5 apart.
- `bench/modal_batch.py --prefill batch --grouped` runs this.

## First version on the L4

This table and the two sections after it use the older code.

| Requests at once | Plain, total | DSpark, total | Speedup | DSpark, decode only | Mean busy slots |
|---|---|---|---|---|---|
| 1 | 15.3 tok/s | 41.5 tok/s | 2.72x | 42.6 tok/s | 1.0 |
| 4 | 50.1 tok/s | 127.8 tok/s | 2.55x | 139.6 tok/s | 3.9 |
| 8 | 81.0 tok/s | 180.4 tok/s | 2.23x | 204.8 tok/s | 7.0 |
| 16 | 113.9 tok/s | **244.3 tok/s** | **2.15x** | 291.0 tok/s | 13.7 |

- Total speed includes reading the prompts. Compiling at startup is left out. Plain decoding is compiled and uses the same queue.
- With 8 requests, checking 8 tokens for each takes 102 ms and one plain step takes 92 ms, so checking extra tokens stays cheap (`bench/probe_batch.py`).
- From those step times I projected 2.7x at 8 requests. The rounds ran as fast as projected. The rest was lost to prompts, which are read one at a time while the other requests wait, and to slots that stay empty at the end of the queue.
- Each setting ran twice in one container. In bf16 the speeds matched within 0.2%, and the tokens were the same.
- With one request, all 48 outputs equal those of the single-request decoder.
- Between 21 and 25 of 48 DSpark outputs differ from plain decoding at the same batch size. At each first difference the top two logits were at most 0.25 apart, which fits bf16 rounding. On tiny float32 models the outputs are equal.
- Peak GPU memory was 19.5 GB with 8 requests and 20.2 GB with 16.
- `bench/modal_batch.py` runs this and `bench/report_batch.py` makes the table.

## With the 4-bit target

| Requests at once | Plain, total | DSpark, total | Speedup | Time per DSpark round, 4-bit | Same, bf16 |
|---|---|---|---|---|---|
| 1 | 25.9 tok/s | **69.1 tok/s** | **2.67x** | 49 ms | 86 ms |
| 8 | 128.3 tok/s | 134.7 tok/s | 1.05x | 178 ms | 126 ms |
| 16 | 138.4 tok/s | 134.8 tok/s | 0.97x | 336 ms | 172 ms |

- In 4-bit the time per round grows almost in line with the number of tokens checked, so checking extra tokens is no longer cheap. The torchao 4-bit kernel is the likely cause. I have not profiled it.
- Plain 4-bit decoding is still faster than plain bf16 at every size here.
- On this GPU I would use bf16 with DSpark for several requests, and 4-bit for one request or when bf16 does not fit.
- The two runs of each setting gave the same tokens, and speeds within 3%. Peak GPU memory was 10.7 GB with 16 requests.
- I only tried K=7. A shorter draft could do better in 4-bit.

## Faster GPUs

The same decoder in bf16 on larger GPUs, with prompts still read one at a time. 192 requests (the 48 prompts four times), or 48 with one slot, measured 2026-12-27. The cost uses Modal's list price that day for the GPU alone (L4 $0.74, A100 40 GB $2.19 and H100 $4.29 per hour) and assumes a full queue.

| GPU | Requests at once | Plain, total | DSpark, total | Speedup | DSpark, GPU cost per 1M tokens |
|---|---|---|---|---|---|
| L4 | 16 | 114 tok/s | 266 tok/s | 2.3x | $0.78 |
| A100 | 1 | 61 tok/s | 172 tok/s | 2.8x | $3.53 |
| A100 | 16 | 479 tok/s | 966 tok/s | 2.0x | $0.63 |
| A100 | 64 | 732 tok/s | 1,067 tok/s | 1.5x | $0.57 |
| H100 | 1 | 115 tok/s | 328 tok/s | 2.9x | $3.64 |
| H100 | 16 | 945 tok/s | 1,994 tok/s | 2.1x | $0.60 |
| H100 | 64 | 1,157 tok/s | 1,607 tok/s | 1.4x | $0.74 |

On the H100, reading prompts one at a time took 33% of the time with 16 requests and 55% with 64. `batch.py` can now read up to four prompts in one compiled pass, straight into their slots (`batch_prefill=True`). Both ways ran in the same container on one H100:

| Requests at once | One at a time, DSpark | In groups, DSpark | Gain | In groups, plain | GPU cost per 1M tokens, DSpark in groups |
|---|---|---|---|---|---|
| 16 | 1,961 tok/s | 2,476 tok/s | 1.26x | 1,061 tok/s | $0.48 |
| 64 | 2,409 tok/s | **3,337 tok/s** | **1.39x** | 1,853 tok/s | **$0.36** |

- The old way depends a lot on the machine. With 64 requests it gave 1,607 tok/s in one container and 2,409 in another, so I only compare the two ways inside one container.
- The L4 ran out of memory with 32 requests in this version.
- Each setting ran twice in one container, with the same tokens and speeds within 1.2%.
- Up to 115 of 192 outputs differ between DSpark and plain decoding, or between the two ways of reading prompts. Where DSpark and plain first differ, the top two logits were at most 0.5 apart.
- The compiled pass covers prompts of up to 64 tokens. Longer ones are read in groups without compiling. The [current speeds](#current-speeds-on-the-l4-and-a100) on the L4 and A100 read prompts in groups, but I have not timed that change alone there.
- `bench/modal_batch.py --gpu H100 --prefill both` runs the comparison.

## Faster attention with many requests

The stock attention code copies the cached keys and values 4 times for this model, in every step and for every request. `grouped.py` reads one copy (first built for [the 32B](copying.md#closing-most-of-the-gap)). With many requests this matters more, because the weights are still read only once per step. Same H100 test with 192 requests and prompts read in groups. Old and new attention ran in the same container, measured 2026-12-29.

| Requests at once | Decoding | Old attention | New attention | Gain | GPU cost per 1M tokens, new |
|---|---|---|---|---|---|
| 16 | Plain | 1,098 tok/s | 1,504 tok/s | 1.37x | $0.79 |
| 16 | DSpark | 2,536 tok/s | **3,105 tok/s** | 1.22x | $0.38 |
| 64 | Plain | 1,846 tok/s | 3,224 tok/s | 1.75x | $0.37 |
| 64 | DSpark | 3,382 tok/s | **4,664 tok/s** | 1.38x | **$0.26** |

- **DSpark's lead over plain decoding gets smaller**, from 2.3x to 2.1x with 16 requests and from 1.8x to 1.45x with 64. Plain decoding needs more steps for the same tokens, so it lost more time to the copying.
- Between old and new attention, 107 to 125 of the 192 answers differ. At each first difference the top two logits were at most 0.375 apart, so these are near ties. I did not score the answers for quality.
- Each setting ran twice, with speeds within 0.4%.
- The [arrival test](#arrivals-with-the-faster-attention) also ran with the new attention. So do the [current speeds on the L4 and A100](#current-speeds-on-the-l4-and-a100). The older L4 and A100 tables use the old one.
- It is off by default. Call `use_grouped_attention(model)` and pass `grouped=True` to `BatchDraft` to use it.
- `bench/modal_probe_attention.py::full` runs this.

## More requests on the H100

Three changes since the test above, all measured on H100s with the faster attention on 2026-12-29:

- The cache holds 184 tokens per request, the most this test needs, and no longer 512 (see [KV cache size](one-request.md#kv-cache-size)).
- The queue is longer. With 192 requests for 64 slots, DSpark kept only 48 slots busy on average, because the queue ran out.
- Each round sends the data of all requests to the GPU in one transfer. Before, it did several small operations per request. The answers stayed exactly the same.

| Slots | Requests | DSpark, small operations | DSpark, one transfer | Plain, one transfer | DSpark against plain | GPU cost per 1M tokens, DSpark |
|---|---|---|---|---|---|---|
| 64 | 192 | 5,614 tok/s | 6,142 tok/s | 5,191 tok/s | 1.18x | $0.19 |
| 64 | 768 | 5,633 tok/s | **6,981 tok/s** | 5,071 tok/s | **1.38x** | $0.17 |
| 128 | 1,536 | 6,147 tok/s | **7,763 tok/s** | 7,241 tok/s | 1.07x | **$0.15** |

- **With 128 requests at once and 7 guesses DSpark hardly helps.** [Fewer guesses](#fewer-guesses-in-this-decoder) help more. Checking its guesses takes 32 ms there, against 14 ms for a plain step, and the draft takes another 8 ms.
- The time in a DSpark round outside the two models fell from 8 to 0.6 ms with 64 slots and from 17 to 2.3 ms with 128.
- Each row ran in its own container, so small differences between rows may come from the machine. Each setting ran twice, with speeds within 1.3%.
- The queue repeats the same 48 prompts. DSpark and plain decoding differ on about 60% of the outputs, and at each first difference the top two logits were at most 0.5 apart. I did not score the answers for quality.
- `bench/modal_probe_attention.py::queue` runs this.

## vLLM with many requests

Qwen3-8B in bf16 on one H100, a full queue of the same 48 prompts repeated, up to 128 new tokens, greedy, measured 2026-12-29. Both engines ran one after the other in the same container. Times cover the whole queue, prompt reading included.

| Racer | 64 slots, 768 requests | 128 slots, 1,536 requests |
|---|---|---|
| This repo, plain | 5,281 tok/s | 7,350 tok/s |
| This repo, DSpark | 7,157 tok/s | 7,913 tok/s |
| vLLM, plain | 8,255 tok/s | **14,355 tok/s** |
| vLLM, DSpark | **11,209 tok/s** | 12,151 tok/s |

- With each engine at its best, vLLM is 1.6x faster with 64 slots and 1.8x with 128.
- Both use the same DSpark weights and 7 guesses per round. With 64 slots DSpark gives both engines 1.36x. With 128 it gives 1.08x here and 0.85x in vLLM, so with 7 guesses plain decoding is the better choice in vLLM there. With [fewer guesses](#fewer-guesses-in-vllm) DSpark wins again.
- vLLM's plain decoding is 1.6x to 2.0x faster than mine here. Most of that was [my code copying the cache](#writing-to-the-cache-in-place). After that fix vLLM is about 1.2x to 1.4x faster in plain decoding.
- vLLM ran with its default settings, apart from the number of slots and prefix caching. I turned prefix caching off, because the queue repeats prompts.
- Each setup ran twice after a warm-up, with speeds within 1%. The token counts of all setups are within 0.2%.
- Many answers differ between any two setups, also between plain and DSpark in this repo. I did not check near ties or score quality for vLLM.
- `bench/modal_race_batch.py` runs this and `bench/report_race_batch.py` makes the table.

## Fewer guesses in vLLM

The race above used 7 guesses per round and vLLM's default settings. vLLM can also check fewer guesses when it is busy, with DSpark's own confidence score (`enable_adaptive_verification`, off by default). Same model, prompts and queue as the race, all setups in one container on an H100, measured 2026-12-29.

| Setup in vLLM 0.36.0 | 64 slots, 768 requests | 128 slots, 1,536 requests |
|---|---|---|
| Plain | 8,011 tok/s | 13,885 tok/s |
| DSpark, 7 guesses | 10,923 tok/s (1.36x) | 11,838 tok/s (0.85x) |
| DSpark, 7 guesses, adaptive checking | 12,569 tok/s (1.57x) | 14,417 tok/s (1.04x) |
| DSpark, 3 guesses | **12,916 tok/s (1.61x)** | **15,874 tok/s (1.14x)** |

- **With 128 requests DSpark can still beat plain decoding.** It needs fewer guesses. An earlier version of this page only had the row with 7 guesses, which made DSpark look worse than it is.
- Simply making 3 guesses beat adaptive checking, by 3% with 64 slots and 10% with 128. I have not looked into why.
- I only tried 3 and 7 guesses, on these 48 repeated prompts, so 3 may not be the best number for other text.
- Each setup ran twice after a warm-up, with speeds within 1%. The token counts are the same within 0.01%. I did not check near ties or score quality.
- This repo's own decoder also gains from [fewer guesses](#fewer-guesses-in-this-decoder).
- `bench/modal_race_batch.py::adaptive` runs this and `bench/report_race_batch.py --edits --out race_adaptive_summary.json` makes the table.

## Fewer guesses in this decoder

`generate_batch(..., k=3)` now checks fewer guesses per round. Same prompts and queue as the race, faster attention, prompts read in groups. Each number of slots ran in one container on an H100, measured 2026-12-29.

| Guesses per round | 64 slots, 768 requests | 128 slots, 1,536 requests | Tokens per round, 128 slots | Time per round, 128 slots |
|---|---|---|---|---|
| Plain | 5,181 tok/s | 7,129 tok/s | 1.0 | 15 ms |
| 2 | 6,827 tok/s (1.32x) | 8,504 tok/s (1.19x) | 2.4 | 24 ms |
| 3 | **7,334 tok/s (1.42x)** | **8,928 tok/s (1.25x)** | 2.9 | 27 ms |
| 4 | 7,223 tok/s (1.39x) | 8,620 tok/s (1.21x) | 3.2 | 32 ms |
| 7 | 6,968 tok/s (1.35x) | 7,798 tok/s (1.09x) | 3.7 | 42 ms |

- With 128 slots, 3 guesses are 14% faster than 7. With 64 slots they are 5% faster.
- The first guesses are the same for every setting, because the draft still runs on its full block of 7. Only the checking gets shorter.
- With 128 slots the GPU cost falls to $0.13 per 1M tokens at Modal's list price of 2026-12-27, from $0.15 with 7 guesses.
- The [next section](#writing-to-the-cache-in-place) has faster numbers for 3 and 7 guesses, after a fix.
- vLLM is still much faster. It reaches 15,874 tok/s with 128 slots and 3 guesses.
- Each setting ran twice, with the same DSpark answers and speeds within 2%. DSpark and plain decoding differ on 54% to 63% of the answers. At each first difference the top two logits were at most 0.5 apart. I did not score quality.
- The default is still 7. The [L4 and A100](#fewer-guesses-on-the-l4-and-a100) have their own section. I have not compared fewer guesses for a single request.
- `bench/modal_probe_attention.py::fewer` runs this and `bench/report_guesses.py` makes the table.

## Writing to the cache in place

vLLM's plain decoding was up to 2x faster than mine, so I profiled one plain step of both engines with 128 requests on an H100, measured 2026-12-30.

| One plain step, 128 requests | vLLM 0.36.0 | This repo, before | This repo, after |
|---|---|---|---|
| Whole step, profiler off | 8.2 ms | 14.7 ms | 9.6 ms |
| Copying the cache | almost none | 4.5 ms | almost none |
| GPU idle | 0.2 ms | 1.5 ms | 1.2 ms |

A step adds one token per request to the cache. I wrote it with `scatter_`, and `torch.compile` in PyTorch 2.7.1 turned that into a copy of the whole cache, the write and a copy back, 72 times per step. `index_put_` does the same write, and the compiler can keep it in place. The fix is a few lines in `batch.py`.

Same test as in the section above, before and after the fix:

| Decoding | 64 slots, before | 64 slots, after | 128 slots, before | 128 slots, after |
|---|---|---|---|---|
| Plain | 5,181 tok/s | 6,464 tok/s | 7,129 tok/s | 9,916 tok/s |
| DSpark, 3 guesses | 7,334 tok/s (1.42x) | **8,216 tok/s (1.27x)** | 8,928 tok/s (1.25x) | **10,199 tok/s (1.03x)** |
| DSpark, 7 guesses | 6,968 tok/s (1.35x) | 7,613 tok/s (1.18x) | 7,798 tok/s (1.09x) | 8,534 tok/s (0.86x) |

- **Everything got faster, but DSpark's lead got smaller.** Plain decoding takes more steps for the same tokens, so it lost more time to the copying. With 128 slots 3 guesses are only just ahead, and 7 are slower than plain decoding.
- With 128 slots and 3 guesses the GPU cost is $0.12 per 1M tokens at Modal's list price of 2026-12-27.
- vLLM's best is still 1.6x faster at both sizes. [Larger prompt groups](#reading-more-prompts-at-a-time) cut that to about 1.3x.
- With 128 slots and 3 guesses, reading prompts now takes about 35% of the time.
- Before and after ran in different containers on the same type of GPU. Each setting ran twice, with speeds within 2%.
- The fix changed none of the answers in four of the six settings, 14 of 1,536 in one and 78 of 768 in another. DSpark and plain decoding differ on about 60% of the answers, and at each first difference the top two logits were at most 0.5 apart. I did not score quality.
- **The changed answers fit rounding.** Between the runs before and after the fix on all three GPUs, 1,561 answers changed. Prompts repeat, so these are 356 different cases. In all of them both tokens at the first difference were at most 0.5 below the model's top logit, and in 348 at most 0.25. The top two logits are that close (0.25) at only 6.4% of all positions. I measured this with the model on one L4, one request at a time.
- Only this section, the [current speeds on the L4 and A100](#current-speeds-on-the-l4-and-a100), [fewer guesses on the L4 and A100](#fewer-guesses-on-the-l4-and-a100) and [prompt groups](#reading-more-prompts-at-a-time) use the fix. The other tables with this repo's decoder, arrivals included, use the older code, so DSpark's lead may be smaller there too.
- `bench/modal_profile_gap.py` runs the profile, `bench/report_profile_gap.py` makes its table, and `bench/modal_probe_attention.py::fewer --ks 3,7` runs the speed test. `bench/modal_change_gaps.py` checks the changed answers.

## Fewer guesses on the L4 and A100

The same comparison on the two smaller GPUs, with the cache fix. All three settings of a GPU ran in one container. The A100 was measured 2026-12-30 and the L4 2026-12-31.

| Decoding | L4, 32 requests at once, 384 in the queue | A100, 64 at once, 768 in the queue |
|---|---|---|
| Plain | 381 tok/s | 3,252 tok/s |
| DSpark, 3 guesses | **590 tok/s (1.55x)** | **3,595 tok/s (1.11x)** |
| DSpark, 7 guesses | 539 tok/s (1.41x) | 3,007 tok/s (0.92x) |

- **3 guesses are faster than 7 on both**, by 10% on the L4 and 20% on the A100. On the A100 that turns a loss against plain decoding into a gain.
- With 3 guesses the GPU cost per 1M tokens is $0.35 on the L4 and $0.17 on the A100, against $0.54 and $0.19 for plain decoding. This uses Modal's list price of 2026-12-27.
- Checking 3 guesses takes 83 ms on the L4 and 24 ms on the A100. Checking 7 takes 122 ms and 42 ms.
- Each setting ran twice, with the same DSpark answers and speeds within 1%. DSpark and plain decoding differ on 51% to 64% of the answers. At each first difference the top two logits were at most 0.5 apart. I did not score quality.
- I only tried 3 and 7 guesses, at one load per GPU. With fewer requests at once 7 may still be better.
- Both runs came before the decoder changes of 2026-12-31, which among other things skip some unused work in the draft. On one H100 with 64 requests those changes made no real difference. Plain decoding went from 6,382 to 6,371 tok/s and 3 guesses from 8,185 to 8,206, with the same answers. The old and new code took turns in one container (`bench/modal_old_new.py`). I did not test the changes with random arrivals or with the new `--short-width` setting.
- `bench/modal_probe_attention.py::fewer --gpu L4 --sizes 32x384 --ks 3,7` runs the L4 part, and `--gpu A100 --sizes 64x768` the other.

## Reading more prompts at a time

With 128 slots and 3 guesses, reading prompts took about 35% of the time. The decoder read up to 4 new prompts together, and it did so as soon as one slot was free, so most groups were small. `generate_batch` now takes two settings. `prefill_rows` is the largest group (1, 4, 8 or 16), and `refill_at` is how many slots must be free before it reads. Total tokens per second, all settings of a size in one container on an H100, measured 2026-12-31.

| Group size, free slots to wait for | Plain, 64 slots | 3 guesses, 64 slots | Plain, 128 slots | 3 guesses, 128 slots |
|---|---|---|---|---|
| 4, 1 (default) | 6,537 | 8,297 | 10,166 | 10,240 |
| 8, 1 | 6,820 | 8,431 | 10,968 | 10,690 |
| 4, 4 | 6,582 | 9,320 | 10,252 | 10,731 |
| 8, 8 | 6,874 | **9,815** | 10,928 | 11,622 |
| 16, 16 | **6,938** | 9,571 | **11,403** | **11,832** |
| 16, 32 | not run | not run | 11,311 | 11,373 |

- **3 guesses get 18% faster with 64 slots and 16% faster with 128.** The best setting waited for an eighth of the slots both times. Waiting for a quarter was slower, because more slots sit empty.
- **DSpark's lead over the best plain setting is 1.41x with 64 slots and only 1.04x with 128.** With 128 slots plain decoding gains 12% as well.
- Larger groups alone help 3 guesses little (2% and 4%). Its answers finish at different times, so without waiting the average group with 64 slots was 2 prompts. Plain answers mostly finish together.
- With 128 slots and 3 guesses, prompt reading falls from 6.8 to 3.2 s per run, and the average group grows from 2.7 to 10.9 prompts.
- At Modal's list price of 2026-12-27 the GPU cost per 1M tokens is $0.12 with 64 slots and $0.10 with 128.
- vLLM's best is still 1.32x faster with 64 slots and 1.34x with 128. It was measured earlier, in other containers.
- **This is for a full queue.** A free slot waits for others, so a new request can start later. I did not measure that delay, and the code does not allow these settings together with random arrivals or small batches.
- Each setting ran twice, with the same answers and speeds within 2%. With 3 guesses, 461 of 768 answers (8, 8) and 856 of 1,536 (16, 16) differ from the default setting. At each first difference the top two logits were at most 0.25 apart. I did not score quality.
- I picked the best setting on the same 48 repeated prompts it was measured on, so another load may need another one. I have not tried the L4 or A100.
- `bench/modal_probe_attention.py::groups` runs this and `bench/report_prefill_groups.py` makes the numbers.

## Copying with many requests

`batch.py` cannot copy from the prompt, so I tested this in vLLM only. Qwen3-8B in bf16 with vLLM 0.36.0, greedy, on the same 50 code edits as [the first copying test](copying.md#copying-from-the-prompt), repeated to fill the queue. Up to 1,024 new tokens, measured 2026-12-29. Copying is vLLM's `ngram` method with matches of 1 to 16 tokens. Each number of slots ran on its own H100, with all four setups in the same container.

| Setup | 1 slot, 50 requests | 16 slots, 200 requests | 64 slots, 500 requests |
|---|---|---|---|
| Plain | 150 tok/s | 1,923 tok/s | 5,266 tok/s |
| Copying 8 tokens | 620 tok/s (4.1x) | 6,730 tok/s (3.5x) | 10,180 tok/s (1.9x) |
| Copying 32 tokens | **842 tok/s (5.6x)** | 5,097 tok/s (2.7x) | 5,513 tok/s (1.05x) |
| DSpark, 7 tokens | 770 tok/s (5.1x) | **8,185 tok/s (4.3x)** | **12,603 tok/s (2.4x)** |

- For code edits like these, copy 32 tokens with one request. With 16 or more, use DSpark if there is a trained draft for the model, and copy 8 tokens if there is none.
- Longer copies win with one request and lose with many. The likely reason is that every request adds 32 tokens to check in each round. I have not profiled it, and I only tried 8 and 32.
- DSpark gains more here than on the 48 prompts in the race above (2.4x against 1.36x with 64 slots). Answers there stop at 128 tokens, so the two tests are not directly comparable.
- Times cover the whole queue, prompt reading included, with prefix caching off. Each setup ran twice after a warm-up, with speeds within 2%.
- Up to 15% of the answers differ from plain decoding. With 64 slots two runs of plain decoding also differ from each other on 9% of the answers. I did not check these for near ties, and I did not run the tests of the edits.
- `bench/modal_race_batch.py::edits` runs this and `bench/report_race_batch.py --edits` makes the table.

## Requests that arrive over time

The tests above start with a full queue. Here 96 requests arrive at random times (Poisson) and take one of 16 slots, bf16, up to 128 new tokens, measured 2026-12-27. Plain decoding and DSpark get the same requests at the same times. Times are medians counted from the arrival, over two random timings (192 requests).

| Target arrival rate | Full answer, plain | Full answer, DSpark | First token, plain | First token, DSpark | Mean busy slots, DSpark |
|---|---|---|---|---|---|
| 0.4 per second | 17.0 s | **6.1 s** | 0.14 s | 0.16 s | 2.4 |
| 0.8 per second | 17.8 s | **6.4 s** | 0.16 s | 0.17 s | 4.4 |
| 1.6 per second | 36.1 s | **6.8 s** | 18.3 s | **0.18 s** | 9.0 |

- DSpark finished sooner on every request.
- The 95th percentile of the full-answer time was 9.1 to 9.9 s with DSpark and 17.4 to 56.1 s with plain decoding.
- At 1.6 per second plain decoding cannot keep up, so its waiting time grows with the length of the test. The 36.1 s holds for this test only.
- The random timings came out a little slower than the target. At 1.6 the real rate was 1.3 per second in one and 1.6 in the other.
- Reading one prompt pauses the other requests for about 0.08 s.
- Every round here runs all 16 slots, also when most are empty. The next section changes that.
- `bench/modal_arrivals.py` runs this and `bench/report_arrivals.py` makes the table.

## Smaller batches when it is quiet

Here each round runs the smallest of 1, 2, 4, 8 or 16 slots that holds the active requests. A request in a higher slot moves down when needed. The requests, timings and rates are the ones above, and fixed and small batches ran in the same container on an L4, measured 2026-12-28. Times are median full answers over 192 requests per rate.

| Target arrival rate | DSpark, 16 slots | DSpark, small batches | Gain | Plain, 16 slots | Plain, small batches |
|---|---|---|---|---|---|
| 0.4 per second | 5.9 s | **3.3 s** | 1.79x (1.75 to 1.87) | 16.3 s | 10.8 s |
| 0.8 per second | 6.2 s | **3.8 s** | 1.62x (1.55 to 1.68) | 16.9 s | 16.7 s |
| 1.6 per second | 6.6 s | **5.6 s** | 1.17x (1.13 to 1.25) | 33.4 s | 32.9 s |

- With small batches on both sides, DSpark finishes 3.3x sooner than plain decoding at 0.4 per second and 4.4x sooner at 0.8. At 1.6 plain decoding cannot keep up, so I give no ratio there.
- Plain decoding gains only at the lowest rate. It is slower, so more requests overlap and most slots stay busy.
- **An answer can now depend on how busy the server is.** Of the 192 DSpark answers per rate, 70 to 100 differ from the fixed batch. At each first difference the top two logits were at most 0.25 apart, so these are near ties. I did not score the answers for quality.
- Fixed batches stay the default. Pass `sizes=(1, 2, 4, 8, 16)` to `generate_batch` to use small ones, with the same sizes on `BatchTarget` and `BatchDraft` when they are compiled.
- `bench/modal_arrivals.py::main --small-batches` runs this, and `bench/modal_arrivals.py::gaps` measures the near ties.

## Arrivals with the faster attention

The two tests above use the old attention code. Here is the same test with small batches and the [faster attention](#faster-attention-with-many-requests), measured 2026-12-29. Requests, timings and rates are the same. Times are median full answers over 192 requests per rate.

| Target arrival rate | DSpark, old | DSpark, new | Plain, old | Plain, new | DSpark against plain, old | DSpark against plain, new |
|---|---|---|---|---|---|---|
| 0.4 per second | 3.3 s | **3.1 s** | 10.8 s | 9.5 s | 3.3x | **3.1x** (2.9 to 3.2) |
| 0.8 per second | 3.8 s | **3.5 s** | 16.7 s | 10.5 s | 4.4x | **3.0x** (2.9 to 3.2) |
| 1.6 per second | 5.6 s | **4.1 s** | 32.9 s | 13.7 s | overloaded | overloaded |

- With 16 slots a plain round drops from 124 to 81 ms and a DSpark round from 163 to 118 ms.
- Plain decoding gains more. At 0.8 per second it was close to its limit, so faster rounds also shorten its queue. At 1.6 it still cannot keep up.
- Old and new ran in different containers on the same type of GPU. The 0.4 rate comes from a second run, because my connection dropped during the first.
- At each rate 104 to 118 of the 192 DSpark answers differ from the old attention. I did not check these for near ties. On the H100 all such changes were near ties.
- This ran with a cache of 512 tokens per request. The benchmark now uses a [smaller cache](one-request.md#kv-cache-size), so a new run should be somewhat faster for both.
- `bench/modal_arrivals.py::main --small-batches --grouped` runs this.
