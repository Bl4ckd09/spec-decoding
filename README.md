# Speculative decoding from scratch

Speculative decoder (`specdec.py`, Algorithm 1 of arXiv 2211.17192), compared with llama.cpp on the same weights.

**Best result: 2.9x plain decoding speed on one L4 (43.5 against 15.1 tok/s), with a DSpark draft that proposes 7 tokens per round.** This comes from three runs on 48 prompts, with a 95% interval of 2.74x to 3.02x. Against plain decoding that is also compiled, the gain is 2.75x. Code prompts reach 3.4x and chat prompts 2.5x.

**With a 4-bit target the same setup reaches 76.6 tok/s**, 2.70x compiled 4-bit plain decoding. With greedy decoding I found no clear loss in answer quality. On 1,319 GSM8K maths questions the 4-bit model got 93.9% right, against 93.4% for bf16. On 591 Python problems it passed 80.4% against 80.5%. It did pass fewer problems when asked for only the code. An earlier version of this page said the 4-bit model answers slightly worse, see the [correction](#answer-quality).

Faster tokens did not mean faster answers. On 300 coding problems with normal prompts, the 4-bit target took about as long per answer as bf16, because it writes more. Asking for only the code cut the bf16 time by about half with no drop in problems passed. See [whole-answer time](#whole-answer-time).

**On one L4 the bf16 decoder reaches 411 tok/s in total with 16 requests at once and 527 with 32**, 2.0x and 1.5x plain decoding with the same batching. The 4-bit target is faster for one request, but with 8 or more it falls behind bf16 and speculation stops helping. See [several requests at once](#several-requests-at-once).

**On one H100 it reaches 7,763 tok/s in total with 128 requests at once**, but that is only 1.07x plain decoding with the same batching. With 64 at once DSpark reaches 6,981 tok/s, 1.38x plain. An earlier version of this page gave 3,337 tok/s and a lead of 1.8x. Much of that lead came from slow code that cost plain decoding more. See [more requests on the H100](#more-requests-on-the-h100). The A100 shows the same with 64 requests, where the lead is 1.08x.

**On code edits, copying drafts from the prompt reaches 147 tok/s on one L4**, 10x plain decoding and 1.94x DSpark alone. One H100 reaches 979 tok/s. On the usual 48 prompts it changes nothing. See [copying from the prompt](#copying-from-the-prompt). With many edits at once, copy shorter pieces: in vLLM with 64 at once, copying 8 tokens gives 1.9x plain decoding and copying 32 gives 1.05x. See [copying with many requests](#copying-with-many-requests).

**Copying also works without a draft model.** On 47 code edits that played no part in choosing the settings, Qwen2.5-Coder-32B runs at 5.4x compiled plain decoding (213 against 39 tok/s on one H200) and solves the same 35. On the first 50 edits it was 6.0x (192 against 32 tok/s on one H100). See [copying without a draft](#copying-without-a-draft).

**vLLM is much faster with many requests at once.** On the same H100 with the same model and draft weights, vLLM 0.36.0 reaches 11,209 tok/s with 64 requests at once against 7,157 here, and 14,355 against 7,913 with 128. Use vLLM for real work. DSpark gives both engines the same 1.36x with 64 requests, and with 128 it makes vLLM slower. See [vLLM with many requests](#vllm-with-many-requests).

**With one request at a time the gap to vLLM is small.** With the same copying rule on the same H100, vLLM 0.36.0 is 1.08x faster on those 47 edits (210 against 194 tok/s, prompt reading included). It was 1.3x faster before I [fixed the attention code](#closing-most-of-the-gap). Copying gives both engines about the same gain. For real use I would pick vLLM. See [the race](#race-against-vllm).

**When requests arrive at random times, full answers come 3.1x sooner than with plain decoding** (3.1 s against 9.5 s at 0.4 requests per second on an L4). Both use smaller batches when few requests are active, and the faster attention. See [arrivals with the faster attention](#arrivals-with-the-faster-attention).

This page used to lead with 3.1x, from one run on 16 prompts. Those 16 gave the same speed again, but 32 new prompts were slower (42.2 tok/s). Tables below use the first 16 unless they say 48. On the first 16, llama.cpp with the same draft weights is slightly faster than this decoder, at 48.5 against 46.5 tok/s.

| Version | Best speed | Against eager plain |
|---|---|---|
| First version, eager, 1.7B draft | 16.3 tok/s | 1.07x |
| Compiled, 0.6B draft, K=4 | 30.6 tok/s | 2.00x |
| DFlash draft, K=15 | 38.5 tok/s | 2.54x |
| DSpark draft, K=7 | **46.5 tok/s** | **3.07x** |

Setup for this table: Qwen3-8B target, Qwen3-0.6B, Qwen3-1.7B, DFlash and DSpark drafts, bf16, one Modal L4, 16 prompts (8 code, 8 chat), 128 new tokens, measured 2026-12-25 and 2026-12-26. Speed is decode only. Each baseline is the mean of a run before and a run after the sweep, which differed by at most 0.4%.

![Speed against K with the generic drafts](results/fast_chart.png)

## Repeated runs

DSpark at K=7 and temperature 0, 48 prompts (24 code, 24 chat), 128 new tokens, three runs in separate containers, measured 2026-12-26.

| Prompts | Eager plain | Compiled plain | DSpark | Against eager plain | Against compiled plain | Accepted |
|---|---|---|---|---|---|---|
| All 48 | 15.1 tok/s | 15.8 tok/s | **43.5 tok/s** | **2.88x** (2.74 to 3.02) | **2.75x** (2.63 to 2.89) | 39% |
| Code | 15.1 tok/s | 15.8 tok/s | 51.3 tok/s | 3.39x (3.17 to 3.62) | 3.24x (3.04 to 3.46) | 49% |
| Chat | 15.1 tok/s | 15.8 tok/s | 37.7 tok/s | 2.49x (2.33 to 2.68) | 2.39x (2.23 to 2.56) | 32% |

- Brackets are 95% bootstrap intervals over prompts.
- The three DSpark runs reached 43.4 to 43.6 tok/s and gave the same tokens each time. Almost all of the spread is between prompts.
- Per prompt, the gain over compiled plain decoding runs from 1.8x to 4.4x in the first run.
- DSpark and compiled plain decoding produced different token sequences for 23, 20 and 21 of the 48 prompts across the three runs. Against eager plain decoding, DSpark differed on 29 prompts in each run. The speed comparison does not establish answer quality.
- In the INT4 runs, DSpark differed from compiled plain decoding on 22 prompts per run. DSpark produced the same token sequences across all three INT4 repeats.

### Checking a repeat run

`bench/modal_repeat.py` records the Git commit, source hashes, model revisions and encoded prompt hashes. Each result row includes its seed. The worker records the GPU, package versions and result file hashes. Commit changes to the experiment code and prompt file before launching.

Run `uv run python bench/report_repeat.py results/<run>` to check the files and write `summary.json` inside that run. The report compares output token IDs by prompt. A difference means at least one token changed. The cause and effect on quality require separate evaluation.

The two original datasets have no launch manifest. The reporter checks their file hashes and labels them `historical_only`. New runs require a matching manifest. The hashes detect changed files but cannot authenticate their author. Model revisions identify the requested checkpoints. The runner does not hash the weight files.

### KV cache size

In eager execution, DFlash and DSpark now read the occupied cache prefix. Batches use the longest active prefix and mask shorter rows individually. The draft also attends to its proposal block.

Compiled repeat and batch benchmarks keep a fixed width throughout each run for graph reuse. They reserve space for the longest prompt, the generation budget and eight verification positions. Batched prefill also reserves at least 64 positions when enabled. The saved measurements above predate this change.

## Several requests at once

`batch.py` decodes several prompts together. Each request accepts its own number of draft tokens, and when an answer ends its slot takes the next prompt. Same 48 prompts as above, all queued at the start, bf16, K=7, temperature 0, measured 2026-12-27.

### Current speeds on the L4 and A100

Measured 2026-12-29 with everything that came later on this page: [faster attention](#faster-attention-with-many-requests), prompts read in groups, a cache of 184 tokens per request and one transfer per round.

| GPU | Requests at once | Queue | Plain, total | DSpark, total | Speedup | DSpark, GPU cost per 1M tokens |
|---|---|---|---|---|---|---|
| L4 | 1 | 48 | 16.0 tok/s | 43.2 tok/s | 2.71x | $4.76 |
| L4 | 4 | 48 | 59.1 tok/s | 142.6 tok/s | 2.42x | $1.44 |
| L4 | 8 | 48 | 112.9 tok/s | 239.6 tok/s | 2.12x | $0.86 |
| L4 | 16 | 192 | 209.5 tok/s | 410.6 tok/s | 1.96x | $0.50 |
| L4 | 32 | 384 | 354 tok/s | **527 tok/s** | 1.49x | **$0.39** |
| A100 | 1 | 48 | 67 tok/s | 192 tok/s | 2.86x | $3.17 |
| A100 | 16 | 192 | 939 tok/s | 1,763 tok/s | 1.88x | $0.35 |
| A100 | 64 | 768 | 2,574 tok/s | **2,774 tok/s** | 1.08x | **$0.22** |

- **The more requests at once, the less DSpark helps.** With 64 on the A100 it gains only 8%.
- Compared with the first versions below, DSpark is 1.5x faster on the L4 with 16 requests and 2.6x on the A100 with 64. Plain decoding gained more at most sizes, so DSpark's lead is mostly smaller. The A100 row with 64 also has a longer queue than before (768 requests, was 192).
- With 32 requests the L4 used to run out of memory. It now peaks at 19.9 GB.
- The cost uses Modal's list price of 2026-12-27 for the GPU alone and assumes a full queue.
- Each setting ran twice in one container, with the same DSpark tokens and speeds within 2%. DSpark and plain decoding differ on 54% to 67% of the answers. At each first difference the top two logits were at most 0.5 apart.
- `bench/modal_batch.py --prefill batch --grouped` runs this.

### First version on the L4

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

### With the 4-bit target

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

### Faster GPUs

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

### Faster attention with many requests

The stock attention code copies the cached keys and values 4 times for this model, in every step and for every request. `grouped.py` reads one copy (first built for [the 32B](#closing-most-of-the-gap)). With many requests this matters more, because the weights are still read only once per step. Same H100 test with 192 requests and prompts read in groups. Old and new attention ran in the same container, measured 2026-12-29.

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

### More requests on the H100

Three changes since the test above, all measured on H100s with the faster attention on 2026-12-29:

- The cache holds 184 tokens per request, the most this test needs, and no longer 512 (see [KV cache size](#kv-cache-size)).
- The queue is longer. With 192 requests for 64 slots, DSpark kept only 48 slots busy on average, because the queue ran out.
- Each round sends the data of all requests to the GPU in one transfer. Before, it did several small operations per request. The answers stayed exactly the same.

| Slots | Requests | DSpark, small operations | DSpark, one transfer | Plain, one transfer | DSpark against plain | GPU cost per 1M tokens, DSpark |
|---|---|---|---|---|---|---|
| 64 | 192 | 5,614 tok/s | 6,142 tok/s | 5,191 tok/s | 1.18x | $0.19 |
| 64 | 768 | 5,633 tok/s | **6,981 tok/s** | 5,071 tok/s | **1.38x** | $0.17 |
| 128 | 1,536 | 6,147 tok/s | **7,763 tok/s** | 7,241 tok/s | 1.07x | **$0.15** |

- **With 128 requests at once DSpark hardly helps.** Checking its guesses takes 32 ms there, against 14 ms for a plain step, and the draft takes another 8 ms.
- The time in a DSpark round outside the two models fell from 8 to 0.6 ms with 64 slots and from 17 to 2.3 ms with 128.
- Each row ran in its own container, so small differences between rows may come from the machine. Each setting ran twice, with speeds within 1.3%.
- The queue repeats the same 48 prompts. DSpark and plain decoding differ on about 60% of the outputs, and at each first difference the top two logits were at most 0.5 apart. I did not score the answers for quality.
- `bench/modal_probe_attention.py::queue` runs this.

### vLLM with many requests

Qwen3-8B in bf16 on one H100, a full queue of the same 48 prompts repeated, up to 128 new tokens, greedy, measured 2026-12-29. Both engines ran one after the other in the same container. Times cover the whole queue, prompt reading included.

| Racer | 64 slots, 768 requests | 128 slots, 1,536 requests |
|---|---|---|
| This repo, plain | 5,281 tok/s | 7,350 tok/s |
| This repo, DSpark | 7,157 tok/s | 7,913 tok/s |
| vLLM, plain | 8,255 tok/s | **14,355 tok/s** |
| vLLM, DSpark | **11,209 tok/s** | 12,151 tok/s |

- With each engine at its best, vLLM is 1.6x faster with 64 slots and 1.8x with 128.
- Both use the same DSpark weights and 7 guesses per round. With 64 slots DSpark gives both engines 1.36x. With 128 it gives 1.08x here and 0.85x in vLLM, so there plain decoding is the better choice in vLLM.
- vLLM's plain decoding is 1.6x to 2.0x faster than mine. I have not profiled where that comes from.
- vLLM ran with its default settings, apart from the number of slots and prefix caching. I turned prefix caching off, because the queue repeats prompts.
- Each setup ran twice after a warm-up, with speeds within 1%. The token counts of all setups are within 0.2%.
- Many answers differ between any two setups, also between plain and DSpark in this repo. I did not check near ties or score quality for vLLM.
- `bench/modal_race_batch.py` runs this and `bench/report_race_batch.py` makes the table.

### Copying with many requests

`batch.py` cannot copy from the prompt, so I tested this in vLLM only. Qwen3-8B in bf16 with vLLM 0.36.0, greedy, on the same 50 code edits as [the first copying test](#copying-from-the-prompt), repeated to fill the queue. Up to 1,024 new tokens, measured 2026-12-29. Copying is vLLM's `ngram` method with matches of 1 to 16 tokens. Each number of slots ran on its own H100, with all four setups in the same container.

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

### Requests that arrive over time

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

### Smaller batches when it is quiet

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

### Arrivals with the faster attention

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
- This ran with a cache of 512 tokens per request. The benchmark now uses a [smaller cache](#kv-cache-size), so a new run should be somewhat faster for both.
- `bench/modal_arrivals.py::main --small-batches --grouped` runs this.

## Copying from the prompt

In a code edit most of the answer repeats the input. `lookup.py` looks for an earlier copy of the last 4 or more tokens and proposes the 32 tokens that followed it, with no draft model. When there is no match it does a normal DSpark round. The target checks every token either way. bf16, one request at a time, temperature 0, measured 2026-12-27.

| Prompts | Plain, compiled | DSpark | DSpark and copying | Copying against DSpark |
|---|---|---|---|---|
| 50 code edits | 14.7 tok/s | 75.8 tok/s | **147.3 tok/s** | **1.94x** (1.75 to 2.14) |
| The 48 prompts above | 15.7 tok/s | 43.5 tok/s | 43.3 tok/s | 1.00x (0.98 to 1.01) |

- The code edits are a random 50 of the 105 problems in [CanItEdit](https://huggingface.co/datasets/nuprl/CanItEdit), after leaving out 8 with long prompts. The model gets the code and an instruction, and returns the whole edited file. The edits are scored [below](#are-the-edits-right).
- Speeds are decode only. With prompt reading, the median code edit takes 2.1 s, against 3.5 s with DSpark and 17.1 s with plain decoding.
- Every code edit got faster, from 1.03x to 3.64x. On the 48 prompts, single prompts range from 0.89x to 1.11x.
- On code edits 45% of rounds copy, and 21 copied tokens are accepted in each of them.
- Before building it I replayed saved answers with measured step times (`bench/modal_copy_probe.py`). My main setting, 16 copied tokens, came out at 1.34x and 32 tokens at 1.62x, so I built the version with 32 after seeing those numbers. The replay used the same 50 problems.
- The real decoder beat the replay because the draft model catches up on copied text in one cheap step.
- DSpark and copying each ran twice with the same tokens and speeds within 0.5%. Plain decoding ran once.
- 6 of 50 code edits and 23 of the 48 outputs differ from plain decoding, against 6 and 21 for DSpark alone. At each first difference the top two logits were at most 0.5 apart.
- The batched decoder does not copy yet.

The same test on one H100, still one request at a time:

| Prompts | Plain, compiled | DSpark | DSpark and copying | Copying against DSpark |
|---|---|---|---|---|
| 50 code edits | 92.6 tok/s | 514 tok/s | **979 tok/s** | **1.90x** (1.72 to 2.11) |
| The 48 prompts above | 126 tok/s | 363 tok/s | 359 tok/s | 0.99x (0.98 to 1.00) |

- With prompt reading, the median code edit takes 0.33 s, against 0.52 s with DSpark and 2.70 s with plain decoding.
- One of the 50 code edits got slightly slower (0.98x).
- Plain decoding is slower on the code edits than on the 48 prompts. That test uses a cache of 2,048 tokens instead of 512, which may be the reason. I have not tested it.
- DSpark and copying each ran twice with the same tokens and speeds within 2%.
- 4 of 50 code edits differ from plain decoding, and 3 with DSpark alone. In one of the DSpark ones the top two logits were 0.75 apart at the first difference. That is the largest gap I have seen in these tests, so rounding is a less certain explanation there.
- `bench/modal_lookup.py` runs this (`--gpu H100` for the second table) and `bench/report_lookup.py` makes the tables.

### Are the edits right?

I ran CanItEdit's tests on the 50 saved code edits, measured 2026-12-28. An edit counts as solved when the code passes all of the problem's tests.

| Model | Decoding | Solved |
|---|---|---|
| Qwen3-8B | Plain | 22 of 50 |
| Qwen3-8B | DSpark | 23 of 50 |
| Qwen3-8B | DSpark and copying | 23 of 50 |
| Qwen2.5-Coder-32B | Plain | **31 of 50** |
| Qwen3-Coder-30B-A3B | Plain | 30 of 50 |

- The Qwen3-8B scores are the same on the L4 and the H100. One problem separates 22 from 23, where the two decoders wrote different code.
- Qwen2.5-Coder-32B solves 9 problems that plain Qwen3-8B fails and loses none (exact McNemar p = 0.004). Qwen3-Coder-30B-A3B solves 9 and loses 1 (p = 0.02).
- With 50 problems the scores are rough. The 95% interval for 31 of 50 is 48% to 74%.
- All 50 reference edits pass the same tests, and none of the unedited programs do.
- The generated code runs in Modal containers with no network access.
- `bench/modal_edit_models.py` runs the two larger models, `bench/modal_score_edits.py` runs the tests and `bench/report_score_edits.py` makes the table.

### Copying without a draft

I have no trained draft for Qwen2.5-Coder-32B. `generate_copy` in `lookup.py` copies when it finds a match and otherwise decodes one token as usual. The first test uses the same 50 code edits on one H100, bf16, one request at a time, temperature 0, measured 2026-12-28.

| Decoding | Speed | Against plain (95% interval) | Median edit, with prompt reading | Solved |
|---|---|---|---|---|
| Plain, compiled | 32.0 tok/s | 1x | 7.6 s | 31 of 50 |
| Copy after 4 matching tokens | 142 tok/s | 4.45x (3.79 to 5.24) | 2.1 s | 31 of 50 |
| Copy after 1 matching token | **192 tok/s** | **6.01x** (5.10 to 7.12) | 1.4 s | 31 of 50 |

- Checking 33 tokens takes 33 ms and making one token takes 31 ms, so a wrong guess costs little and it pays to copy on a weak match.
- Every edit got faster. The 1-token rule ranges from 1.9x to 20.6x, and the 4-token rule from 1.3x to 15.5x.
- With the 1-token rule all 50 answers equal plain decoding. With the 4-token rule one differs, and the top two logits were 0.125 apart there.
- I picked the 1-token rule after replaying saved answers to these same 50 problems, so I tested it again on other edits, below. The 4-token rule was fixed before that.
- Each copying rule ran twice with the same tokens and nearly the same speeds. Plain decoding ran once.
- Peak GPU memory was 66 GB.
- I only tested code edits here. Text that repeats less will gain less.

The second test uses the CanItEdit problems outside those 50, with both rules unchanged. I asked Modal for an H100 and got an H200, which is faster, so compare the speedups with the first table and not the speeds.

| Decoding | Speed | Against plain (95% interval) | Median edit, with prompt reading | Solved |
|---|---|---|---|---|
| Plain, compiled | 39.2 tok/s | 1x | 8.0 s | 35 of 47 |
| Copy after 4 matching tokens | 151 tok/s | 3.85x (3.24 to 4.62) | 1.9 s | 35 of 47 |
| Copy after 1 matching token | **213 tok/s** | **5.42x** (4.55 to 6.49) | 1.5 s | 35 of 47 |

- These edits had less to copy. The 1-token rule gave 5.6 tokens per step, against 6.3 in the first test.
- Every edit got faster again, by at least 1.6x with the 1-token rule and 1.25x with the 4-token rule.
- One answer differs from plain decoding with the 1-token rule, at an exact tie between the top two logits. Three differ with the 4-token rule, with gaps of at most 0.125.
- 55 problems were left, and 8 of them are too long for the 2,048-token cache.
- Two of the 47 cannot be solved in this setup, because their reference edits fail too. One needs Flask, which the test container does not have.
- `bench/modal_copy_large.py` runs both tests (`--unseen` for the second) and `bench/report_copy_large.py` makes the tables.

### Race against vLLM

Same model and the same 47 edits as the second test above, bf16, greedy, one request at a time, measured 2026-12-28. Both engines ran one after the other in the same container on one H100. Times cover the whole request, prompt reading included.

| Racer | Speed | Against its own plain | Median edit | Solved |
|---|---|---|---|---|
| This repo, plain | 30.3 tok/s | 1x | 10.3 s | 35 of 47 |
| This repo, copy after 1 matching token | 160 tok/s | 5.27x | 1.9 s | 35 of 47 |
| vLLM, plain | 40.0 tok/s | 1x | 7.8 s | 35 of 47 |
| vLLM, `ngram` | **209 tok/s** | 5.21x | 1.4 s | 35 of 47 |
| vLLM, `suffix`, 8 tokens | 160 tok/s | 4.00x | 2.0 s | 35 of 47 |
| vLLM, `suffix`, 32 tokens | 209 tok/s | 5.21x | 1.4 s | 35 of 47 |

- vLLM's `ngram` was faster on all 47 edits. In total it needed 77% of the time of this decoder (95% interval 76% to 77%), so it is 1.3x faster.
- `ngram` was set to the same rule as this repo: the longest match of 1 to 16 tokens, the latest one first, then 32 tokens. So the difference is the engine and not the rule. vLLM needs about 25 ms for one token, against 33 ms here.
- vLLM's `suffix` can also copy from earlier answers. I turned that off, because this decoder only looks at the current request.
- vLLM ran with `max_num_seqs=1`, without prefix caching and without turning tokens into text. Two warm-up edits per setup are not timed.
- Up to 7 of the 47 answers differ between two racers. Every setup solves the same number.
- This race covers one request at a time. There is another one [with many requests](#vllm-with-many-requests).
- `bench/modal_race.py` runs this and `bench/report_race.py` makes the table.

### Closing most of the gap

In this model every set of keys and values is shared by 5 query heads. With a mask, the stock attention code first copies them 5 times, over the whole 2,048-token cache and in every step. `grouped.py` reads one copy. I timed one step of the 32B on an H100, measured 2026-12-29:

| Attention code | PyTorch | 1 token | 33 tokens |
|---|---|---|---|
| Stock | 2.7.1 | 32.0 ms | 33.8 ms |
| `grouped.py` | 2.7.1 | **26.0 ms** | **27.8 ms** |
| Stock | 2.14.0 | 28.4 ms | 31.7 ms |
| `grouped.py` | 2.14.0 | 30.0 ms | 29.2 ms |

Then I ran the race again with `grouped.py` on PyTorch 2.7.1, with the same 47 edits and both engines in one container on an H100:

| Racer | Speed | Against its own plain | Median edit | Solved |
|---|---|---|---|---|
| This repo, plain | 38.1 tok/s | 1x | 8.2 s | 35 of 47 |
| This repo, copy after 1 matching token | 194 tok/s | 5.09x | 1.6 s | 35 of 47 |
| vLLM, plain | 40.6 tok/s | 1x | 7.7 s | 35 of 47 |
| vLLM, `ngram` | **210 tok/s** | 5.18x | 1.4 s | 35 of 47 |

- vLLM's `ngram` was still faster on all 47 edits. It now needs 92% of the time of this decoder (95% interval 91% to 93%).
- With copying, 4 of the 47 answers differ from the first race.
- On an L4 with Qwen3-8B the same change made a step 6% to 7% faster. FlexAttention gave wrong tokens there on PyTorch 2.14 and did not compile on 2.7.1. I did not look into why.
- It is off by default. Call `use_grouped_attention(model)` on a loaded model to use it. The batched decoder can use it too, see [many requests](#faster-attention-with-many-requests). The arrival test has a run with it too. The other numbers on this page do not use it.
- `bench/modal_probe_step.py` times the steps, and `bench/modal_race.py --grouped` runs the race.

## 4-bit target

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

### Answer quality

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

### Code quality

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

### Whole-answer time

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

## DSpark draft

The table in this section is one run on the first 16 prompts. `dspark.py` extends the DFlash code with a small Markov head, so each drafted token depends on the one before it. The trained weights are not mine. They are [deepseek-ai/dspark_qwen3_8b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7) from [DeepSpec](https://github.com/deepseek-ai/DeepSpec). That code is MIT, but the weights page lists no licence, so check before you reuse them. This repo does not include them.

| Draft | K | Temperature | Speed | Against eager plain | Against compiled plain | Accepted | Tokens per round |
|---|---|---|---|---|---|---|---|
| DSpark | 4 | 0 | 39.2 tok/s | 2.59x | 2.48x | 59% | 3.30 |
| DSpark | 5 | 0 | 42.2 tok/s | 2.79x | 2.68x | 52% | 3.55 |
| DSpark | 7 | 0 | **46.5 tok/s** | **3.07x** | **2.95x** | 43% | 3.92 |
| DSpark | 7 | 0.8 | 45.5 tok/s | 3.00x | 2.88x | 42% | 3.85 |
| DFlash, same session | 15 | 0 | 38.4 tok/s | 2.54x | 2.44x | 15% | 3.17 |

- DSpark beats DFlash on 14 of 16 prompts.
- One draft pass takes 18 ms and one target check 69 ms.
- llama.cpp with the same weights gets 48.5 tok/s at K=7, with 45% accepted and 4.06 tokens per round. It ran in a separate container.
- At K=7, 9 of 16 greedy outputs differ from compiled plain decoding. At each first difference the top two logits were at most 0.125 apart, which fits bf16 rounding.
- On a tiny random model the draft picks the same tokens as the authors' code, with logits within 1e-7 (`tests/parity_dspark.py`).
- The confidence head in the checkpoint is loaded but not used.

## DFlash draft

`dflash.py` is a compile-friendly implementation of [DFlash](https://arxiv.org/abs/2602.06036). The trained draft weights are not mine. They are [z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) (MIT), a 5-layer model trained for Qwen3-8B that reads the target's hidden states.

| K | Temperature | Speed | Against eager plain | Against compiled plain | Accepted | Tokens per round |
|---|---|---|---|---|---|---|
| 4 | 0 | 34.0 tok/s | 2.24x | 2.14x | 46% | 2.80 |
| 8 | 0 | 37.9 tok/s | 2.50x | 2.39x | 28% | 3.12 |
| 12 | 0 | 38.4 tok/s | 2.53x | 2.42x | 19% | 3.17 |
| 15 | 0 | **38.5 tok/s** | **2.54x** | **2.43x** | 15% | 3.17 |
| 15 | 0.8 | 33.4 tok/s | 2.20x | 2.11x | 13% | 2.76 |

- One draft pass takes 15 ms and one target check 69 ms, so the target is now about 80% of each round.
- The gain flattens after K=8, because long runs of accepted tokens are rare on these prompts.
- llama.cpp with the same weights gets 36.5 tok/s at K=8 and 37.7 at K=15, with 25% and 15% accepted.
- At K=15, 8 of 16 greedy outputs differ from compiled plain decoding. At each first difference the top two logits were at most 0.125 apart, which fits bf16 rounding.
- On a tiny random model the draft logits match the authors' code within 1e-7 (`tests/parity_dflash.py`).

## Generic drafts at temperature 0, compiled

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

`bench/profile_decoder.py` times one cached forward pass of one token on the L4 (median of 60):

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

Almost everything ran on an L4. Only the [faster GPUs](#faster-gpus) section and parts of [copying from the prompt](#copying-from-the-prompt) use others. Everything outside [several requests at once](#several-requests-at-once) handles one request at a time, except the maths and code quality tests and the first answers of the two larger coding models, which use plain batched generation. The batched decoder is greedy only. Copying is greedy only too. The arrival test covers bf16 with 16 slots and short prompts. Only DSpark at K=7 was repeated on 48 prompts, in bf16 and 4-bit. Every other setting is one run on 16 prompts. Answer quality of the 4-bit target was measured on maths and Python problems, one greedy run each. Whole-answer time is one run per target on short Python problems. The compiled sweep of the generic drafts covers temperature 0 only. Not run on an RTX 4070. Its 12 GB cannot hold the bf16 8B target, and the 4-bit one is untested there.

## Files

| Path | What is in it |
|---|---|
| `specdec.py`, `dflash.py`, `dspark.py`, `lookup.py`, `batch.py`, `int4.py`, `grouped.py` | The decoder: the algorithm, the two trained drafts, copying, batching, 4-bit and faster attention |
| `bench/` | Modal benchmarks, probes, report scripts and prompts |
| `tests/` | Tests and parity checks against the authors' code |
| `results/` | Raw results, summaries and charts |
| `docs/briefs/` | The task briefs each part was built from |

## Run

Run these from the repo root.

    uv run pytest -q
    uv run modal run bench/modal_app.py::smoke
    uv run modal run bench/modal_app.py::main     # about 51 min, about $1.20
    uv run python bench/report.py
    uv run modal run bench/profile_decoder.py     # about 5 min
    uv run modal run bench/modal_fast.py::main    # about 41 min
    uv run python bench/report_fast.py results/<fast run folder>
    uv run modal run bench/modal_dflash.py::main  # about 31 min
    uv run python bench/report_dflash.py results/<dflash run folder>
    uv run modal run bench/modal_dspark.py::main
    uv run python bench/report_dflash.py results/<dspark run folder>
    uv run modal run bench/probe_int4.py
    uv run modal run bench/modal_dspark.py::main --backend hf --target-bits 4
    uv run modal run bench/modal_repeat.py --precision bf16       # or int4-g32
    uv run python bench/report_repeat.py results/<repeat run folder>
    uv run modal run bench/modal_quality.py::main
    uv run python bench/report_quality.py results/<quality run folder>
    uv run modal run bench/modal_code_quality.py::check_reference
    uv run modal run bench/modal_code_quality.py::main
    uv run modal run bench/modal_code_quality.py::score --run-id <code run folder>
    uv run python bench/report_code_quality.py results/<code run folder>
    uv run modal run bench/modal_answer_time.py::main
    uv run modal run bench/modal_answer_time.py::score --run-id <answers run folder>
    uv run python bench/report_answer_time.py results/<answers run folder>
    uv run modal run bench/probe_batch.py
    uv run modal run bench/modal_batch.py         # about 24 min on 3 GPUs
    uv run modal run bench/modal_batch.py --precision int4-g32 --batches 1,8,16
    uv run python bench/report_batch.py results/<batch run folder>
    uv run modal run bench/modal_batch.py --gpu H100 --batches 16,64 --requests 192 --prefill both
    uv run modal run bench/modal_batch.py --gpu A100 --batches 64 --requests 768 --prefill batch --grouped
    uv run modal run bench/modal_probe_attention.py::full    # about 6 min on 2 H100s
    uv run modal run bench/modal_probe_attention.py::queue   # about 5 min on 3 H100s
    uv run modal run bench/modal_race_batch.py               # about 14 min on an H100
    uv run python bench/report_race_batch.py results/<race-batch run folder>
    uv run modal run bench/modal_race_batch.py::edits        # about 12 min on 3 H100s
    uv run python bench/report_race_batch.py results/<race-edits run folder> --edits
    uv run python bench/report_batch.py results/<batch run folder>-grouped --price 4.29 --out batch_gpu_H100_grouped_summary.json
    uv run modal run bench/modal_copy_probe.py
    uv run python bench/report_copy.py results/<copy run folder>
    uv run modal run bench/modal_lookup.py        # about 30 min on 2 GPUs
    uv run python bench/report_lookup.py results/<lookup run folder>
    uv run modal run bench/modal_edit_models.py --folder results/<lookup run folder>
    uv run modal run bench/modal_copy_large.py --folder results/<lookup run folder>    # about 15 min on an H100
    uv run modal run bench/modal_copy_large.py --folder results/<lookup run folder> --unseen
    uv run python bench/report_copy_large.py results/<copy-large run folder>
    uv run modal run bench/modal_race.py --folder results/<lookup run folder>          # about 40 min on an H100
    uv run python bench/report_race.py results/<race run folder>
    uv run modal run bench/modal_probe_step.py    # about 25 min on an H100
    uv run modal run bench/modal_race.py --folder results/<lookup run folder> --setups vllm-plain,vllm-ngram --grouped
    uv run python bench/report_race.py results/<race run folder> --out race_grouped_summary.json
    uv run modal run bench/modal_score_edits.py --folders results/<lookup run folder> --answers results/<copy-large run folder>
    uv run python bench/report_score_edits.py results/<edits-score run folder>
    uv run modal run bench/modal_arrivals.py::main      # about 25 min on 3 GPUs
    uv run python bench/report_arrivals.py results/<arrivals run folder>
    uv run modal run bench/modal_arrivals.py::main --small-batches    # about 40 min on 3 GPUs
    uv run python bench/report_arrivals.py results/<arrivals-small run folder> --out arrivals_small_summary.json
    uv run modal run bench/modal_arrivals.py::gaps --folder results/<arrivals-small run folder>
    uv run modal run bench/modal_arrivals.py::main --small-batches --grouped
    uv run python bench/report_arrivals.py results/<arrivals-small-grouped run folder> --out arrivals_small_grouped_summary.json

## Licence

MIT, see [LICENSE](LICENSE). The Qwen models (Apache 2.0) and the DFlash weights (MIT) have their own licences. The DSpark weights page lists none. `bench/edits.json` and `bench/edits_tests.json` hold problems and tests from CanItEdit (MIT).
