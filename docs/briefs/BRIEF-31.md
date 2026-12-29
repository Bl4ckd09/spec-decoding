# Brief 31: race vLLM with many requests

Qwen3-8B in bf16 on one H100, a full queue, the same 48 prompts repeated, up to 128 new tokens, greedy. Both engines run one after the other in one container.

- 64 slots with 768 requests and 128 slots with 1,536.
- vLLM 0.36.0 plain, and vLLM with the same DSpark draft weights and 7 tokens per round. Prefix caching is off, because the queue repeats prompts.
- This repo with `grouped.py`, plain and DSpark, prompts read in groups.
- Whole time for the queue, prompt reading included, two runs per setup after a warm-up.
