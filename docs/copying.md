# Copying from the prompt

[Back to the README](../README.md)

**On code edits, copying drafts from the prompt reaches 147 tok/s on one L4**, 10x plain decoding and 1.94x DSpark alone. One H100 reaches 979 tok/s. On the usual 48 prompts it changes nothing. See [copying from the prompt](#copying-from-the-prompt). With many edits at once, copy shorter pieces: in vLLM with 64 at once, copying 8 tokens gives 1.9x plain decoding and copying 32 gives 1.05x. See [copying with many requests](many-requests.md#copying-with-many-requests).

**Copying also works without a draft model.** On 47 code edits that played no part in choosing the settings, Qwen2.5-Coder-32B runs at 5.4x compiled plain decoding (213 against 39 tok/s on one H200) and solves the same 35. On the first 50 edits it was 6.0x (192 against 32 tok/s on one H100). See [copying without a draft](#copying-without-a-draft).

**With one request at a time the gap to vLLM is small.** With the same copying rule on the same H100, vLLM 0.36.0 is 1.08x faster on those 47 edits (210 against 194 tok/s, prompt reading included). It was 1.3x faster before I [fixed the attention code](#closing-most-of-the-gap). Copying gives both engines about the same gain. For real use I would pick vLLM. See [the race](#race-against-vllm).

In a code edit most of the answer repeats the input. `lookup.py` looks for an earlier copy of the last 4 or more tokens and proposes the 32 tokens that followed it, with no draft model. When there is no match it does a normal DSpark round. The target checks every token either way. bf16, one request at a time, temperature 0, measured 2026-12-27.

| Prompts | Plain, compiled | DSpark | DSpark and copying | Copying against DSpark |
|---|---|---|---|---|
| 50 code edits | 14.7 tok/s | 75.8 tok/s | **147.3 tok/s** | **1.94x** (1.75 to 2.14) |
| The usual 48 prompts | 15.7 tok/s | 43.5 tok/s | 43.3 tok/s | 1.00x (0.98 to 1.01) |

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
| The usual 48 prompts | 126 tok/s | 363 tok/s | 359 tok/s | 0.99x (0.98 to 1.00) |

- With prompt reading, the median code edit takes 0.33 s, against 0.52 s with DSpark and 2.70 s with plain decoding.
- One of the 50 code edits got slightly slower (0.98x).
- Plain decoding is slower on the code edits than on the 48 prompts. That test uses a cache of 2,048 tokens instead of 512, which may be the reason. I have not tested it.
- DSpark and copying each ran twice with the same tokens and speeds within 2%.
- 4 of 50 code edits differ from plain decoding, and 3 with DSpark alone. In one of the DSpark ones the top two logits were 0.75 apart at the first difference. That is the largest gap I have seen in these tests, so rounding is a less certain explanation there.
- `bench/modal_lookup.py` runs this (`--gpu H100` for the second table) and `bench/report_lookup.py` makes the tables.

## Are the edits right?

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

## Copying without a draft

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

## Race against vLLM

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
- This race covers one request at a time. There is another one [with many requests](many-requests.md#vllm-with-many-requests).
- `bench/modal_race.py` runs this and `bench/report_race.py` makes the table.

## Closing most of the gap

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
- It is off by default. Call `use_grouped_attention(model)` on a loaded model to use it. The batched decoder can use it too, see [many requests](many-requests.md#faster-attention-with-many-requests). The arrival test has a run with it too. The other numbers on this page do not use it.
- `bench/modal_probe_step.py` times the steps, and `bench/modal_race.py --grouped` runs the race.
