# Brief 28: race the 32B copying decoder against vLLM

Qwen2.5-Coder-32B, bf16, greedy, one request at a time, the CanItEdit problems outside the first 50. Both engines run one after the other in the same container, so they share one GPU.

- vLLM 0.36.0 in its own environment, with the same prompt tokens and end tokens, no prefix caching, no detokenizing and `max_num_seqs=1`. Four setups: plain, `ngram` (match 1 to 16, 32 tokens, the same rule as ours), `suffix` with 8 tokens and `suffix` with 32, both without the memory of earlier answers.
- Ours: compiled plain and copying after 1 matching token, unchanged.
- Measure the whole time per edit, prompt reading included. Plain runs once, copying twice. Two warm-up edits per vLLM setup are not timed.
- One failing vLLM setup must not lose the others. Score all answers with `modal_score_edits.py --answers`.
- The report compares every racer with our copying, with a 95% bootstrap interval over edits, and refuses results from different GPUs.
