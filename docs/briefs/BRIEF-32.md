# Brief 32: copying with many requests, in vLLM

Does copying from the prompt still pay off when many code edits run at once? vLLM 0.36.0 only, Qwen3-8B in bf16, one H100 per size, greedy.

- The same 50 code edits as the copy test, repeated: 1 slot with 50 requests, 16 with 200, 64 with 500. Up to 1,024 new tokens. Prefix caching off.
- Setups: plain, `ngram` with 8 and with 32 copied tokens, and DSpark with 7.
- Whole time for the queue, prompt reading included, two runs per setup after a warm-up. All setups of one size share a container.
