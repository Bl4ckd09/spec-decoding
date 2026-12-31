# Running the benchmarks

[Back to the README](../README.md)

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
    uv run modal run bench/modal_probe_attention.py::fewer   # about 17 min on 2 H100s
    uv run modal run bench/modal_probe_attention.py::fewer --gpu L4 --sizes 32x384 --ks 3,7   # about 15 min, or A100 with 64x768
    uv run python bench/report_guesses.py results/<guesses run folder>
    # The command above defaults to $4.29 per GPU hour for recognized H100 runs only.
    # For other GPUs, pass --price. These examples use the historical rates for the saved runs.
    uv run python bench/report_guesses.py results/guesses-L4-20261231T035649Z-d171eb5b --price 0.74 --out guesses_L4_replay.json
    uv run python bench/report_guesses.py results/guesses-A100-20261230T131355Z-ec0671a8 --price 2.19 --out guesses_A100_replay.json
    uv run modal run bench/modal_probe_attention.py::groups   # 64 slots on an H100
    uv run modal run bench/modal_probe_attention.py::groups --sizes 128x1536 --settings 4:1,8:1,4:4,8:8,16:16,16:32   # about 14 min on an H100
    uv run python bench/report_prefill_groups.py results/<prefillgroups run folder>
    OLD_REF=9fd6042 NEW_REF=6a7c6e4 uv run modal run bench/modal_old_new.py   # two commits, about 9 min on an H100
    uv run python bench/report_old_new.py results/<oldnew run folder>
    uv run modal run bench/modal_profile_gap.py              # about 5 min on an H100
    uv run python bench/report_profile_gap.py results/<profile-gap run folder>
    uv run modal run bench/modal_change_gaps.py --old <folders> --new <folders>   # about 2 min on an L4
    uv run modal run bench/modal_race_batch.py               # about 14 min on an H100
    uv run python bench/report_race_batch.py results/<race-batch run folder>
    uv run modal run bench/modal_race_batch.py::adaptive     # about 14 min on an H100
    uv run python bench/report_race_batch.py results/<race-adaptive run folder> --edits --out race_adaptive_summary.json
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
