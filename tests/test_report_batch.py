import json
import sys

import pytest

import report_batch
from report_batch import summarize, summarize_record


def _run(kind, tokens, total, decode, rounds, row_rounds, finish):
    outputs = [[1] * tokens]
    stats = dict(total_seconds=total, decode_seconds=decode, rounds=rounds,
                 row_rounds=row_rounds, prompts=[dict(finish_seconds=finish, tokens=tokens)])
    return dict(kind=kind, outputs=outputs, stats=stats)


def test_report_hand_checked():
    record = dict(
        batch=2, n_differ=1, max_logit_gap=0.25, spec_runs_equal=True, peak_memory_bytes=10,
        runs=[
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8),
            _run("spec", 10, 1.0, 0.5, 2, 4, 0.8),
            _run("plain", 10, 2.0, 1.0, 5, 10, 1.5),
        ],
    )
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


def test_missing_run_raises(tmp_path):
    record = dict(
        batch=1, n_differ=0, max_logit_gap=None, spec_runs_equal=True, peak_memory_bytes=1,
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


def test_mixed_precision_raises(tmp_path):
    (tmp_path / "b1.json").write_text(json.dumps(_full_record(precision="bf16")))
    (tmp_path / "b4.json").write_text(json.dumps(_full_record(batch=4, precision="int4-g32")))
    with pytest.raises(ValueError, match="mixed"):
        summarize(tmp_path)


def test_summary_file_names_and_out(tmp_path, monkeypatch, capsys):
    bf16 = tmp_path / "bf16"
    int4 = tmp_path / "int4"
    bf16.mkdir()
    int4.mkdir()
    (bf16 / "b1.json").write_text(json.dumps(_full_record()))
    (int4 / "b1.json").write_text(json.dumps(_full_record(precision="int4-g32")))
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

    monkeypatch.setattr(sys, "argv", ["report_batch.py", str(bf16), "--out", "batch_bf16_alt.json"])
    report_batch.main()
    assert (output / "batch_bf16_alt.json").is_file()

    monkeypatch.setattr(sys, "argv", ["report_batch.py", str(bf16), "--out", "nested/name.json"])
    with pytest.raises(SystemExit):
        report_batch.main()
