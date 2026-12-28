import json
import sys
from pathlib import Path

import pytest

import modal_copy_large
import report_copy_large


def _stats(seconds, prefill, rounds, tokens, copy_rounds=0):
    return dict(seconds=seconds, prefill_seconds=prefill, rounds=rounds, tokens=tokens,
                drafted=copy_rounds, accepted=copy_rounds, copy_rounds=copy_rounds,
                copy_drafted=copy_rounds, copy_accepted=copy_rounds)


def _write_variant(folder, name, runs, problems, compare=None, identical=True):
    payload = dict(
        model="Qwen2.5-Coder-32B-Instruct",
        revision="rev",
        variant=name,
        min_match=None if name == "plain" else (4 if name == "copy4" else 1),
        gpu_name="NVIDIA H100",
        config=dict(max_new=8),
        peak_memory_bytes=1,
        problems=problems,
        runs=runs,
        identical=identical,
    )
    if compare is not None:
        payload["compare"] = compare
    (folder / f"{name}.json").write_text(json.dumps(payload))


def test_report_copy_large_hand_numbers(tmp_path):
    folder = tmp_path / "copy-large-hand"
    folder.mkdir()
    problems = [
        dict(id="a", text="a", token_ids=[1, 2, 3, 4], n_tokens=4, truncated=True),
        dict(id="b", text="b", token_ids=[5, 6], n_tokens=2, truncated=False),
    ]
    # plain: decode 0.8+0.4=1.2, whole 0.9+0.5=1.4, tokens 6
    # copy4: decode 0.2+0.2=0.4, whole 0.3+0.3=0.6
    # copy1: decode 0.4+0.2=0.6, whole 0.5+0.3=0.8
    plain_runs = [
        dict(stats=[_stats(0.8, 0.1, 4, 4), _stats(0.4, 0.1, 2, 2)], accepted_per_round=[None, None]),
        dict(stats=[_stats(0.8, 0.1, 4, 4), _stats(0.4, 0.1, 2, 2)], accepted_per_round=[None, None]),
    ]
    copy4_runs = [
        dict(stats=[_stats(0.2, 0.1, 1, 4, 1), _stats(0.2, 0.1, 1, 2, 0)],
             accepted_per_round=[[3], [0]]),
        dict(stats=[_stats(0.2, 0.1, 1, 4, 1), _stats(0.2, 0.1, 1, 2, 0)],
             accepted_per_round=[[3], [0]]),
    ]
    copy1_runs = [
        dict(stats=[_stats(0.4, 0.1, 2, 4, 1), _stats(0.2, 0.1, 1, 2, 1)],
             accepted_per_round=[[1], [1]]),
    ]
    _write_variant(folder, "plain", plain_runs, problems)
    _write_variant(folder, "copy4", copy4_runs, problems, compare=dict(n_differ=0, max_gap=None))
    _write_variant(folder, "copy1", copy1_runs, problems, compare=dict(n_differ=1, max_gap=0.5))
    summary = report_copy_large.summarize(folder)
    json.dumps(summary)
    plain = summary["variants"]["plain"]
    copy4 = summary["variants"]["copy4"]
    assert plain["decode_tok_s"] == pytest.approx(6 / 1.2)
    assert plain["whole_tok_s"] == pytest.approx(6 / 1.4)
    assert copy4["decode_tok_s"] == pytest.approx(6 / 0.4)
    assert copy4["tokens_per_round"] == pytest.approx(6 / 2)
    assert copy4["copy_round_share"] == pytest.approx(0.5)
    assert copy4["median_whole_seconds"] == pytest.approx(0.3)
    speed = summary["against_plain"]["copy4"]
    # mean decode seconds: a 0.8/0.2=4, b 0.4/0.2=2; sum 1.2/0.4=3
    assert speed["decode_speedup"] == pytest.approx(1.2 / 0.4)
    assert speed["decode_speedup_median"] == pytest.approx(3.0)
    assert speed["decode_speedup_min"] == pytest.approx(2.0)
    assert speed["decode_speedup_max"] == pytest.approx(4.0)
    assert speed["prompts_slower"] == 0
    assert speed["whole_speedup"] == pytest.approx(1.4 / 0.6)
    assert speed["decode_tok_s_speedup"] == pytest.approx((6 / 0.4) / (6 / 1.2))
    assert speed["n_differ"] == 0
    assert summary["against_plain"]["copy1"]["n_differ"] == 1
    assert summary["against_plain"]["copy1"]["max_gap"] == pytest.approx(0.5)
    assert Path(report_copy_large.RESULTS).name == "results"


def test_report_copy_large_out(tmp_path, monkeypatch):
    folder = tmp_path / "copy-large-out"
    folder.mkdir()
    problems = [dict(id="a", text="a", token_ids=[1, 2], n_tokens=2, truncated=False)]
    run = dict(stats=[_stats(0.2, 0.1, 1, 2)], accepted_per_round=[None])
    for name in ("plain", "copy4", "copy1"):
        compare = None if name == "plain" else dict(n_differ=0, max_gap=None)
        _write_variant(folder, name, [run], problems, compare=compare)
    output = tmp_path / "results"
    monkeypatch.setattr(report_copy_large, "RESULTS", output)
    monkeypatch.setattr(sys, "argv", ["report_copy_large.py", str(folder)])
    report_copy_large.main()
    assert (output / "copy_large_summary.json").is_file()
    monkeypatch.setattr(sys, "argv", ["report_copy_large.py", str(folder), "--out", "nested/name.json"])
    with pytest.raises(SystemExit):
        report_copy_large.main()


def test_modal_copy_large_validates_before_remote(monkeypatch, tmp_path):
    def boom(*_args, **_kwargs):
        raise AssertionError("remote call")

    monkeypatch.setattr(modal_copy_large.prepare, "remote", boom)
    monkeypatch.setattr(modal_copy_large.run, "remote", boom)
    with pytest.raises(ValueError, match="n must be"):
        modal_copy_large.main(str(tmp_path / "lookup-missing"), n=0)
    with pytest.raises(ValueError, match="Missing"):
        modal_copy_large.main(str(tmp_path / "lookup-missing"), n=1)

    folder = tmp_path / "lookup-ok"
    folder.mkdir()
    problems = json.loads(Path(modal_copy_large.ROOT / "bench" / "edits.json").read_text())["problems"]
    ids = [str(row["id"]) for row in problems[:50]]
    (folder / "edits.json").write_text(json.dumps(dict(
        prompts=[dict(id=pid, prompt_ids=[1]) for pid in ids],
        runs=[],
    )))
    picked = modal_copy_large._validate_args(folder, 2)
    assert [row["id"] for row in picked] == ids[:2]
    with pytest.raises(ValueError, match="n must be"):
        modal_copy_large._validate_args(folder, 51)


def test_warm_lengths_uses_inference_mode(monkeypatch):
    import torch
    from lookup import COPY_BLOCK
    import modal_fast

    flags = []
    warmed = set()

    class Target:
        device = "cpu"

        def crop(self, _n):
            return None

        def prefill(self, _prefix):
            flags.append(torch.is_inference_mode_enabled())

        def forward(self, block):
            flags.append(torch.is_inference_mode_enabled())
            warmed.add(len(block))

    monkeypatch.setattr(
        modal_fast, "_graph_guards",
        lambda _device: (lambda _name: None, lambda: None),
    )
    modal_copy_large._warm_lengths(Target(), list(range(COPY_BLOCK + 1)))
    assert flags and all(flags)
    assert 1 in warmed and COPY_BLOCK in warmed


def test_unseen_problems_are_the_rest(tmp_path):
    problems = json.loads(Path(modal_copy_large.ROOT / "bench" / "edits.json").read_text())["problems"]
    every = [str(row["id"]) for row in problems]
    used = every[::2][:50]
    (tmp_path / "edits.json").write_text(json.dumps(dict(prompts=[dict(id=pid) for pid in used])))
    unseen = [row["id"] for row in modal_copy_large.unseen_problems(tmp_path)]
    assert not set(unseen) & set(used)
    assert unseen == [pid for pid in every if pid not in used]
    assert len(unseen) + len(used) == len(every)


def test_split_long():
    rows = [dict(id="a", prompt_ids=[1] * 3), dict(id="b", prompt_ids=[1] * 4)]
    assert modal_copy_large.split_long(rows, 4, False) == (rows, [])
    assert modal_copy_large.split_long(rows, 3, True) == (rows[:1], ["b"])
    with pytest.raises(ValueError, match="exceed"):
        modal_copy_large.split_long(rows, 3, False)
    with pytest.raises(ValueError, match="No prompt fits"):
        modal_copy_large.split_long(rows, 2, True)
