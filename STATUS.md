# Status, 2026-12-25 17:30 KST

- Done: decoder, 18 CPU tests, broken-rule check, smoke run of our decoder on L4.
- Smoke (Qwen3-0.6B draft, K=2, 2 prompts x 32 tokens, too small to conclude from): plain 15.4 to 15.6 tok/s, speculative 13.6 to 16.9 tok/s. Greedy tokens matched plain on both prompts. Peak VRAM 17.6 GB.
- Failing: llamacpp() in modal_app.py. llama-server was not healthy after 180 s. See smoke.log.
- Left: fix llamacpp and rerun `uv run modal run modal_app.py::smoke`, then `uv run modal run modal_app.py::main`, then `uv run python report.py`, write up, commit.
- Before the full run: estimate its time. sweep() may come close to its 2400 s timeout.
- Budget: Sun approved up to $2 of Modal L4 time in total. Actual spend so far was not checked.
