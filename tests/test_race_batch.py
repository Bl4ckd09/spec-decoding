import json
import sys

import pytest

import modal_race_batch
import report_race_batch
from dspark import BLOCK_SIZE
from report_race_batch import summarize, summarize_edits


def _write(folder, gpu="H100"):
    def run(kind, seconds, outputs):
        return dict(kind=kind, outputs=outputs, stats=dict(total_seconds=seconds))

    (folder / "b2.json").write_text(json.dumps(dict(batch=2, n_prompts=2, gpu_name="H100", runs=[
        run("plain", 2.0, [[1, 2], [3, 4]]), run("spec", 1.0, [[1, 2], [3, 5]]),
        run("spec", 0.5, [[1, 2], [3, 5]]), run("plain", 1.0, [[1, 2], [3, 4]])])))
    (folder / "vllm-plain-2.json").write_text(json.dumps(dict(
        gpu_name=gpu, slots=2, requests=2,
        runs=[dict(total_seconds=0.5, tokens=4, outputs=[[1, 2], [3, 4]])])))


def test_summary_by_hand(tmp_path):
    _write(tmp_path)
    [row] = summarize(tmp_path)
    speeds = {name: racer["tok_s"] for name, racer in row["racers"].items()}
    assert speeds == {"ours-plain": 3.0, "ours-dspark": 6.0, "vllm-plain": 8.0}
    assert row["racers"]["ours-dspark"]["differ_from_ours_plain"] == 1
    _write(tmp_path, gpu="H200")
    with pytest.raises(ValueError, match="another GPU"):
        summarize(tmp_path)


def test_same_draft_and_length():
    assert modal_race_batch.DSPARK["num_speculative_tokens"] == BLOCK_SIZE
    assert modal_race_batch.DSPARK["model"] == str(modal_race_batch.DRAFT_PATH)


def test_adaptive_setups():
    setups = modal_race_batch.ADAPTIVE_SETUPS
    dspark = modal_race_batch.DSPARK
    assert dspark == dict(method="dspark", model=str(modal_race_batch.DRAFT_PATH),
                          num_speculative_tokens=7)
    assert setups.keys() == {"plain", "dspark", "dspark3", "adaptive"}
    assert setups["plain"] is None
    assert setups["dspark"] is dspark
    assert setups["dspark3"] == dict(dspark, num_speculative_tokens=3)
    assert setups["adaptive"] == dict(dspark, enable_adaptive_verification=True)


def test_edit_summary_by_hand(tmp_path):
    for name, seconds, outputs in (("plain", 2.0, [[1, 2], [3, 4]]), ("ngram8", 0.5, [[1, 2], [3, 5]])):
        (tmp_path / f"vllm-{name}-2.json").write_text(json.dumps(dict(
            gpu_name="H100", slots=2, requests=2,
            runs=[dict(total_seconds=seconds, tokens=4, outputs=outputs)])))
    [row] = summarize_edits(tmp_path)
    assert row["racers"]["ngram8"]["speedup"] == 4.0
    assert row["racers"]["ngram8"]["differ_from_plain"] == 1
    assert row["racers"]["plain"]["speedup"] == 1.0


@pytest.mark.parametrize(("flags", "name", "summarizer"), [
    ([], "race_batch_summary.json", summarize),
    (["--edits"], "race_edits_summary.json", summarize_edits),
    (["--out", "custom.json"], "custom.json", summarize),
    (["--edits", "--out", "custom.json"], "custom.json", summarize_edits),
])
def test_report_output_name(tmp_path, monkeypatch, flags, name, summarizer):
    _write(tmp_path)
    monkeypatch.setattr(report_race_batch, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["report_race_batch.py", str(tmp_path), *flags])
    report_race_batch.main()
    assert json.loads((tmp_path / name).read_text()) == summarizer(tmp_path)
