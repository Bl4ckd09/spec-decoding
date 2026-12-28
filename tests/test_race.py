import json

import pytest

import modal_race
import report_race
from lookup import COPY_LIMIT, MAX_MATCH
from modal_copy_large import MIN_MATCH


def _write(folder, name, seconds, tokens, gpu="H100", ids=("a", "b")):
    (folder / f"{name}.json").write_text(json.dumps(dict(
        gpu_name=gpu, identical=True,
        problems=[dict(id=pid, token_ids=t, truncated=False) for pid, t in zip(ids, tokens)],
        runs=[dict(stats=[dict(seconds=s, prefill_seconds=0.5, tokens=len(t))
                          for s, t in zip(seconds, tokens)])],
    )))


def test_report_by_hand(tmp_path):
    _write(tmp_path, "copy1", [0.5, 1.5], [[1, 2], [3, 4]])
    _write(tmp_path, "plain", [3.5, 5.5], [[1, 2], [3, 4]])
    _write(tmp_path, "vllm-plain", [2.5, 2.5], [[1, 2], [3, 5]])
    _write(tmp_path, "vllm-ngram", [0.25, 0.75], [[1, 2], [3, 5]])
    summary = report_race.summarize(tmp_path)
    racers = summary["racers"]
    assert racers["copy1"]["speedup_over_own_plain"] == pytest.approx(10 / 3)
    assert racers["copy1"]["whole_tok_s"] == pytest.approx(4 / 3)
    assert racers["vllm-ngram"]["speedup_over_own_plain"] == pytest.approx(3.0)
    assert racers["vllm-ngram"]["ours_faster_by"] == pytest.approx(2 / 3)
    assert racers["vllm-ngram"]["edits_where_ours_is_faster"] == 0
    assert racers["vllm-ngram"]["differ_from_ours"] == 1
    assert racers["vllm-ngram"]["differ_from_own_plain"] == 0
    report_race._show(summary)


def test_report_rejects_other_gpu_or_problems(tmp_path):
    _write(tmp_path, "copy1", [1, 1], [[1], [2]])
    _write(tmp_path, "vllm-plain", [1, 1], [[1], [2]], gpu="H200")
    with pytest.raises(ValueError, match="different GPUs"):
        report_race.summarize(tmp_path)
    _write(tmp_path, "vllm-plain", [1, 1], [[1], [2]], ids=("a", "c"))
    with pytest.raises(ValueError, match="other problems"):
        report_race.summarize(tmp_path)


def test_vllm_ngram_uses_our_rule():
    ngram = modal_race.SETUPS["vllm-ngram"][0]
    assert ngram["num_speculative_tokens"] == COPY_LIMIT
    assert ngram["prompt_lookup_min"] == MIN_MATCH["copy1"]
    assert ngram["prompt_lookup_max"] == MAX_MATCH
    for name in ("vllm-suffix8", "vllm-suffix32"):
        assert modal_race.SETUPS[name][0]["suffix_decoding_corpus_tokens"] == 0


def test_vllm_env_and_args(monkeypatch, tmp_path):
    env = modal_race.vllm_env(dict(PYTHONPATH="/root", PATH="/bin"))
    assert "PYTHONPATH" not in env and env["PATH"] == "/bin" and env["VLLM_NO_USAGE_STATS"] == "1"
    monkeypatch.setattr(modal_race.prepare, "remote", lambda: pytest.fail("remote call"))
    with pytest.raises(ValueError, match="n must be"):
        modal_race.main("unused", n=-1)
    with pytest.raises(ValueError, match="Missing"):
        modal_race.main(str(tmp_path))
