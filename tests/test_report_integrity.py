import json
from pathlib import Path

import pytest

import report_batch
import report_guesses

RESULTS = Path(__file__).parents[1] / "results"
GUESSES = RESULTS / "guesses-H100-20261230T084033Z-f358aea0"


@pytest.fixture
def record():
    return json.loads((GUESSES / "g64.json").read_text())


def test_saved_speedups_and_reordering(record):
    saved = json.loads((RESULTS / "guesses_inplace_summary.json").read_text())
    assert json.loads(json.dumps(report_guesses.summarize(GUESSES))) == saved
    runs = record["runs"]
    runs[0], runs[1] = runs[1], runs[0]
    assert json.loads(json.dumps(report_guesses.summarize_record(record))) == saved[:3]


@pytest.mark.parametrize("fault", [
    "duplicated", "dropped", "short", "baseline", "stale", "repeat", "kind", "missing_k",
    "nan", "infinite", "zero_rounds", "false_equal", "negative_id",
])
def test_guess_mutations(record, fault):
    runs = record["runs"]
    trial = runs[1]
    mutations = {
        "duplicated": lambda: trial["outputs"].extend(trial["outputs"]),
        "dropped": lambda: trial["outputs"].pop(),
        "short": lambda: trial["outputs"][0].pop(),
        "baseline": lambda: record.update(runs=runs[1:-1]),
        "stale": lambda: record["compare"]["3"].update(n_differ=0),
        "repeat": lambda: trial["outputs"][0].__setitem__(0, 123456),
        "kind": lambda: trial.update(kind="plain"),
        "missing_k": lambda: record.update(runs=[r for r in runs if r["k"] != 7]),
        "nan": lambda: trial["stats"].update(total_seconds=float("nan")),
        "infinite": lambda: trial["stats"].update(total_seconds=float("inf")),
        "zero_rounds": lambda: trial["stats"].update(row_rounds=0),
        "false_equal": lambda: record["compare"]["3"].update(spec_runs_equal=False),
        "negative_id": lambda: [r["outputs"][0].__setitem__(0, -1) for r in runs],
    }
    mutations[fault]()
    with pytest.raises(ValueError):
        report_guesses.summarize_record(record)


def test_batch_rejects_changed_outputs():
    path = next(RESULTS.glob("batch-bf16-L4-20261230*/b16.json"))
    record = json.loads(path.read_text())
    assert report_batch.summarize_record(record)["ratio_total"] == pytest.approx(1.90, abs=.005)
    record["runs"][1]["outputs"].pop()
    with pytest.raises(ValueError):
        report_batch.summarize_record(record)


@pytest.mark.parametrize("field", ["n_prompts", "position", "gap"])
def test_batch_rejects_stale_metadata(field):
    path = next(RESULTS.glob("batch-bf16-L4-20261230*/b16.json"))
    record = json.loads(path.read_text())
    if field == "n_prompts":
        record[field] += 1
    else:
        record["differences"][0][field] += 1
    with pytest.raises(ValueError):
        report_batch.summarize_record(record)


@pytest.mark.parametrize("gpu", ["NVIDIA L4", "NVIDIA A100 40GB", "H1000", None])
def test_guesses_need_price_without_known_h100(record, gpu):
    if gpu is None:
        del record["gpu_name"]
    else:
        record["gpu_name"] = gpu
    with pytest.raises(ValueError, match="--price"):
        report_guesses.summarize_record(record)


def test_guess_cli_requires_price_before_writing(record, tmp_path, monkeypatch, capsys):
    record["gpu_name"] = "NVIDIA L4"
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "g64.json").write_text(json.dumps(record))
    monkeypatch.setattr(report_guesses, "RESULTS", tmp_path)
    argv = ["report_guesses.py", str(folder)]
    monkeypatch.setattr("sys.argv", argv)
    output = tmp_path / "guesses_summary.json"
    output.write_text("previous report")
    with pytest.raises(SystemExit) as exc:
        report_guesses.main()
    assert exc.value.code == 1
    assert "--price" in capsys.readouterr().err
    assert output.read_text() == "previous report"

    monkeypatch.setattr("sys.argv", [*argv, "--price", "0.74"])
    report_guesses.main()
    rows = json.loads(output.read_text())
    assert [row["k"] for row in rows] == [None, 3, 7]
    for row in rows:
        expected = 0.74 * 1_000_000 / (row["total_tok_s"][0] * 3600)
        assert row["dollars_per_million_tokens"] == pytest.approx(expected)


@pytest.mark.parametrize("gpu", ["H100", "NVIDIA H100", "NVIDIA H100 80GB HBM3"])
def test_h100_default_hourly_price(record, gpu):
    record["gpu_name"] = gpu
    rows = report_guesses.summarize_record(record)
    assert rows
    for row in rows:
        expected = 4.29 * 1_000_000 / (row["total_tok_s"][0] * 3600)
        assert row["dollars_per_million_tokens"] == pytest.approx(expected)


@pytest.mark.parametrize("price", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_h100_rejects_invalid_explicit_price(record, price):
    with pytest.raises(ValueError, match="Invalid hourly price"):
        report_guesses.summarize_record(record, price=price)


def test_guess_folder_checks_price_for_each_gpu(tmp_path):
    (tmp_path / "g64.json").symlink_to(GUESSES / "g64.json")
    later = json.loads((GUESSES / "g128.json").read_text())
    later["gpu_name"] = "NVIDIA L4"
    (tmp_path / "g128.json").write_text(json.dumps(later))
    with pytest.raises(ValueError, match="--price.*L4"):
        report_guesses.summarize(tmp_path)
