# Brief 30: close the step-time gap with vLLM

A 32B step takes 32 to 34 ms here and about 25 ms in vLLM.

- Stage 1 (`bench/modal_probe_step.py`): time one step on an H100 with other attention code and a newer PyTorch. Continue only if a step gets at least 3 ms faster.
- Stage 3: `grouped.py` holds the attention code that won. `use_grouped_attention(model)` switches a loaded model. Prompts still use the stock kernel. The default stays as it is.
- Race again: `bench/modal_race.py --grouped`, same 47 edits, same container as vLLM. Score the answers and compare them with the first race.
