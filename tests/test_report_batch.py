import json
import sys

import pytest

import report_batch
from report_batch import summarize, summarize_record


def _run(kind, tokens, total, decode, rounds, row_rounds, finish, prefill=0.4, mode=None):
    outputs = [[1] * tokens]
    stats = dict(total_seconds=total, decode_seconds=decode, prefill_seconds=prefill, rounds=rounds,
                 row_rounds=row_rounds, prompts=[dict(finish_seconds=finish, tokens=tokens)])
    run = dict(kind=kind, outputs=outputs, stats=stats)
    if mode is not None:
        run["prefill"] = mode
    return run


def _expand_requests(record):
    record["n_prompts"] = 96
    # Scale duration with work to preserve the hand-computed rate and round time.
    for run in record["runs"]:
        run["outputs"] *= 96
        stats = run["stats"]
        stats["prompts"] *= 96
        for key in ("total_seconds", "decode_seconds", "prefill_seconds", "rounds", "row_rounds"):
            stats[key] *= 96


def test_report_hand_checked():
    record = dict(
        batch=2, n_differ=1, max_logit_gap=0.25, spec_runs_equal=True, peak_memory_bytes=10,
        n_prompts=1,
        runs=[
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8),
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5),
        ],
    )
    for run in record["runs"][1:3]:
        run["outputs"][0][0] = 2
    got = summarize_record(record)
    assert got["plain"]["total_tok_s"] == (5.0, [5.0, 5.0])
    assert got["plain"]["decode_tok_s"] == (10.0, [10.0, 10.0])
    assert got["spec"]["total_tok_s"] == (10.0, [10.0, 10.0])
    assert got["spec"]["decode_tok_s"] == (20.0, [20.0, 20.0])
    assert got["ratio_total"] == pytest.approx(2.0)
    assert got["ratio_decode"] == pytest.approx(2.0)
    assert got["spec"]["tokens_per_round_per_row"] == pytest.approx(2.5)
    assert got["spec"]["mean_active_rows"] == pytest.approx(2.0)
    assert got["plain"]["mean_finish_seconds"] == pytest.approx(1.5)
    assert got["plain"]["decode_ms_per_round"] == pytest.approx(200.0)
    assert got["spec"]["decode_ms_per_round"] == pytest.approx(250.0)
    assert got["n_differ"] == 1
    assert got["max_logit_gap"] == 0.25
    assert "overhead_ms_per_round" not in got["plain"]
    assert "dollars_per_million_tokens" not in got["spec"]


def test_overhead_and_price_hand_checked():
    record = dict(
        batch=2, n_differ=1, max_logit_gap=0.25, spec_runs_equal=True, peak_memory_bytes=10,
        n_prompts=48, requests=96, gpu="A100",
        step_ms=dict(plain=10.0, check=20.0, draft=5.0),
        runs=[
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8),
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5),
        ],
    )
    _expand_requests(record)
    for run in record["runs"][1:3]:
        run["outputs"][0] = [2] * 10
    got = summarize_record(record, price=3.6)
    # plain 200 - 10; spec 250 - (20 + 5)
    assert got["plain"]["overhead_ms_per_round"] == pytest.approx(190.0)
    assert got["spec"]["overhead_ms_per_round"] == pytest.approx(225.0)
    # 3.6 $/h, 5 tok/s plain and 10 tok/s spec
    assert got["plain"]["dollars_per_million_tokens"] == pytest.approx(200.0)
    assert got["spec"]["dollars_per_million_tokens"] == pytest.approx(100.0)
    assert got["requests"] == 96


def test_missing_run_raises(tmp_path):
    record = dict(
        batch=1, n_differ=0, max_logit_gap=None, spec_runs_equal=True, peak_memory_bytes=1,
        n_prompts=1,
        runs=[
            _run("plain", 4, 1.0, 0.5, 2, 2, 0.4),
            _run("spec", 4, 1.0, 0.5, 1, 1, 0.3),
            _run("plain", 4, 1.0, 0.5, 2, 2, 0.4),
        ],
    )
    (tmp_path / "b1.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="missing"):
        summarize(tmp_path)


def _full_record(batch=1, precision=None):
    record = dict(
        batch=batch, n_differ=0, max_logit_gap=None, spec_runs_equal=True, peak_memory_bytes=1,
        n_prompts=1,
        runs=[
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8),
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5),
        ],
    )
    if precision is not None:
        record["precision"] = precision
    return record


def test_missing_precision_defaults_to_bf16(tmp_path):
    (tmp_path / "b1.json").write_text(json.dumps(_full_record()))
    rows = summarize(tmp_path)
    assert rows[0]["batch"] == 1
    assert report_batch._folder_precision([_full_record()]) == "bf16"


def test_missing_gpu_defaults_to_l4(tmp_path):
    (tmp_path / "b1.json").write_text(json.dumps(_full_record()))
    rows = summarize(tmp_path)
    assert rows[0]["requests"] == 1
    assert report_batch._folder_gpu([_full_record()]) == "L4"


def test_mixed_precision_raises(tmp_path):
    (tmp_path / "b1.json").write_text(json.dumps(_full_record(precision="bf16")))
    (tmp_path / "b4.json").write_text(json.dumps(_full_record(batch=4, precision="int4-g32")))
    with pytest.raises(ValueError, match="mixed"):
        summarize(tmp_path)


def test_mixed_gpu_raises(tmp_path):
    left = _full_record()
    right = _full_record(batch=4)
    left["gpu"] = "L4"
    right["gpu"] = "H100"
    (tmp_path / "b1.json").write_text(json.dumps(left))
    (tmp_path / "b4.json").write_text(json.dumps(right))
    with pytest.raises(ValueError, match="mixed"):
        summarize(tmp_path)


def test_summary_file_names_and_out(tmp_path, monkeypatch, capsys):
    bf16 = tmp_path / "bf16"
    int4 = tmp_path / "int4"
    a100 = tmp_path / "a100"
    bf16.mkdir()
    int4.mkdir()
    a100.mkdir()
    (bf16 / "b1.json").write_text(json.dumps(_full_record()))
    (int4 / "b1.json").write_text(json.dumps(_full_record(precision="int4-g32")))
    a100_record = _full_record()
    a100_record["gpu"] = "A100"
    a100_record["requests"] = 96
    _expand_requests(a100_record)
    a100_record["step_ms"] = dict(plain=10.0, check=20.0, draft=5.0)
    (a100 / "b1.json").write_text(json.dumps(a100_record))
    output = tmp_path / "out"
    monkeypatch.setattr(report_batch, "RESULTS", output)

    monkeypatch.setattr(sys, "argv", ["report_batch.py", str(bf16)])
    report_batch.main()
    assert (output / "batch_summary.json").is_file()
    saved = json.loads((output / "batch_summary.json").read_text())
    assert saved[0]["spec"]["decode_ms_per_round"] == pytest.approx(250.0)
    assert "250.00" in capsys.readouterr().out

    bf16_saved = (output / "batch_summary.json").read_text()
    monkeypatch.setattr(sys, "argv", ["report_batch.py", str(int4)])
    report_batch.main()
    assert (output / "batch_int4-g32_summary.json").is_file()
    assert (output / "batch_summary.json").read_text() == bf16_saved

    monkeypatch.setattr(sys, "argv", ["report_batch.py", str(a100), "--price", "3.6"])
    report_batch.main()
    assert (output / "batch_bf16_A100_summary.json").is_file()
    a100_saved = json.loads((output / "batch_bf16_A100_summary.json").read_text())
    assert a100_saved[0]["spec"]["overhead_ms_per_round"] == pytest.approx(225.0)
    assert a100_saved[0]["spec"]["dollars_per_million_tokens"] == pytest.approx(100.0)
    assert a100_saved[0]["requests"] == 96
    printed = capsys.readouterr().out
    assert "overhead=225.00" in printed
    assert "$/Mtok=100.0000" in printed

    monkeypatch.setattr(sys, "argv", ["report_batch.py", str(bf16), "--price", "0"])
    with pytest.raises(SystemExit):
        report_batch.main()

    monkeypatch.setattr(sys, "argv", ["report_batch.py", str(bf16), "--out", "batch_bf16_alt.json"])
    report_batch.main()
    assert (output / "batch_bf16_alt.json").is_file()

    monkeypatch.setattr(sys, "argv", ["report_batch.py", str(bf16), "--out", "nested/name.json"])
    with pytest.raises(SystemExit):
        report_batch.main()


def test_report_groups_prefill_modes(tmp_path):
    record = dict(
        batch=2, n_differ=1, max_logit_gap=0.25, spec_runs_equal=True, peak_memory_bytes=10,
        n_prompts=1,
        prefill_compare=dict(
            single=dict(n_differ=1, max_logit_gap=0.25, spec_runs_equal=True),
            batch=dict(n_differ=0, max_logit_gap=None, spec_runs_equal=True),
        ),
        runs=[
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5, prefill=0.5, mode="single"),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8, prefill=0.2, mode="single"),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8, prefill=0.2, mode="single"),
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5, prefill=0.5, mode="single"),
            _run("plain", 10, 4.0, 2.0, 5, 10, 1.5, prefill=1.0, mode="batch"),
            _run("spec", 10, 2.0, 1.0, 2, 4, 0.8, prefill=0.4, mode="batch"),
            _run("spec", 10, 2.0, 1.0, 2, 4, 0.8, prefill=0.4, mode="batch"),
            _run("plain", 10, 4.0, 2.0, 5, 10, 1.5, prefill=1.0, mode="batch"),
        ],
    )
    for run in record["runs"][1:3]:
        run["outputs"][0][0] = 2
    (tmp_path / "b2.json").write_text(json.dumps(record))
    rows = summarize(tmp_path)
    assert [row["prefill"] for row in rows] == ["single", "batch"]
    assert rows[0]["plain"]["prefill"] == pytest.approx(0.5)
    assert rows[0]["plain"]["prefill_share"] == pytest.approx(0.25)
    assert rows[0]["spec"]["prefill"] == pytest.approx(0.2)
    assert rows[0]["spec"]["prefill_share"] == pytest.approx(0.2)
    assert rows[0]["n_differ"] == 1
    assert rows[1]["plain"]["total_tok_s"][0] == pytest.approx(2.5)
    assert rows[1]["plain"]["prefill"] == pytest.approx(1.0)
    assert rows[1]["plain"]["prefill_share"] == pytest.approx(0.25)
    assert rows[1]["spec"]["prefill_share"] == pytest.approx(0.2)
    assert rows[1]["n_differ"] == 0
    old = _full_record()
    (tmp_path / "b2.json").write_text(json.dumps(old))
    missing = summarize(tmp_path)
    assert missing[0]["prefill"] == "single"
    assert missing[0]["plain"]["prefill_share"] == pytest.approx(0.2)
