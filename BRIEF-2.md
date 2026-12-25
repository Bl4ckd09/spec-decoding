# Fix round 1. Work only in ~/spec-decoding, edit modal_app.py and report.py only.
1. Root cause: llama-server in the pinned image listens on 9931 by default, `_http` uses 8080. Pass `--host 127.0.0.1 --port 8080` in base_flags and add both flags to the required list.
2. gpu_options timeout 3600. 
3. sweep() diagnostics: do not replay the spec run and do not replay in full. For each prompt that differs from the baseline, find the first differing position (or length difference), replay plain only up to position + 1 tokens with gaps, check the replay equals the baseline prefix, and record one dict `first_mismatch` = {position, plain_token, spec_token, plain_top2_logit_gap}. If a replay prefix differs, record `replay_changed: true` in place of raising. Equal prompts get `first_mismatch: null`. Remove `_mismatches`.
4. Save each config's rows BEFORE the diagnostics, then save again after them.
5. Smoke entrypoint: add `backend: str = "both"` (both, hf, llama) so the llama.cpp path can be rerun alone. Same for `main`.
6. llamacpp rows: raise an error if a spec config has drafted == 0 over all prompts (it means drafting was silently off).
7. report.py: replace greedy_mismatches with `prompts_diverged` (count of prompts whose greedy tokens differ from plain_start, for both backends, from token_ids). Keep the full completeness check. Accept rows from more than one run folder on the command line (`runs` nargs="*").
Do NOT run modal commands. No commits. No em dashes or semicolons in prose and comments.
Done: `uv run pytest -q` exits 0, `uv run python -m py_compile modal_app.py report.py` exits 0.
Do not stop to ask for approval. Deliver the finished file.
