import json

import pytest
import torch

from modal_change_gaps import collect_pairs, first_difference, measure_pair, summarise, unique_pairs


def _folder(path, *runs, gpu="NVIDIA L4", batch=1, requests=None):
    path.mkdir(exist_ok=True)
    requests = len(runs[0]["outputs"]) if requests is None else requests
    (path / f"b{batch}.json").write_text(json.dumps(
        dict(gpu_name=gpu, batch=batch, requests=requests, runs=runs)))
    return path


def _run(outputs, kind="plain", **extra):
    return dict(kind=kind, outputs=outputs, **extra)


def test_pairs_counted_and_deduplicated(tmp_path):
    old = [[1, 2]] * 50
    new = [[1, 3]] + [[1, 2]] * 47 + [[1, 3], [1, 4]]
    h100 = "NVIDIA H100 80GB HBM3"
    olds = [_folder(tmp_path / "o1", _run(old), _run(old, "spec"), _run(new)),
            _folder(tmp_path / "o2", _run(old, k=None), _run(old, "spec", k=3),
                    _run(old, "spec", k=4), gpu=h100)]
    news = [_folder(tmp_path / "n1", _run(new), _run(old, "spec"), _run(old)),
            _folder(tmp_path / "n2", _run(new, "spec", k=3), gpu=h100)]
    found = collect_pairs(olds, news)
    pairs = {(0, (1, 2), (1, 3)): 2, (1, (1, 2), (1, 4)): 1}
    assert found == {
        ("L4", 1, 50, "plain", None): dict(requests=50, changed=3, pairs=pairs),
        ("L4", 1, 50, "spec", None): dict(requests=50, changed=0, pairs={}),
        ("H100", 1, 50, "spec", 3): dict(requests=50, changed=3, pairs=pairs),
    }
    assert unique_pairs(found) == list(pairs)


def test_bad_folders_raise(tmp_path):
    a = _folder(tmp_path / "a", _run([[1], [2]]))
    b = _folder(tmp_path / "b", _run([[1], [3]]))
    other = _folder(tmp_path / "c", _run([[1], [2]]), batch=4)
    short = _folder(tmp_path / "d", _run([[1]]), requests=2)
    with pytest.raises(ValueError, match="no old run"):
        collect_pairs([a], [other])
    with pytest.raises(ValueError, match="twice"):
        collect_pairs([a, b], [b])
    with pytest.raises(ValueError, match="twice"):
        collect_pairs([a], [a, b])
    with pytest.raises(ValueError, match="2 old and 1 new"):
        collect_pairs([a], [short])


def test_first_difference():
    assert first_difference([1, 2, 3], [1, 5, 3]) == (1, 2, 5)
    assert first_difference([1, 2], [1, 2, 0]) == (2, None, 0)
    assert first_difference((1, 2, 3), (1,)) == (1, 2, None)
    assert first_difference([1], [1]) is None


def _summary(rows, yardstick=((0.25, 0.5), (0.75, 2.0))):
    pairs = {(i, (0,), (1,)): 2 for i in range(len(rows) + 1)}
    found = {("L4", 4, 10, "plain", None): dict(requests=10, changed=2 * len(pairs), pairs=pairs)}
    summary = summarise(found, dict(zip(pairs, rows)), yardstick)
    return summary["settings"][0], summary["yardstick_share"]


def test_summarise_flags_token_far_below_near_tie():
    # Tokens 0 and 1 are nearly tied, token 2 is 0.6 below, token 3 is 0.5 below.
    logits = torch.tensor([2.0, 1.9, 1.4, 1.5, 1.45])
    row, share = _summary([
        measure_pair(logits, 0, 0, 2),
        measure_pair(logits, 0, 2, 1),
        measure_pair(logits, 0, 4, 2),
        measure_pair(logits, 0, 0, 3),
    ])
    assert (row["requests"], row["changed"], row["unique"], row["measured"]) == (10, 10, 5, 4)
    assert row["largest_below_top"] == pytest.approx(0.6)
    assert row["over_0_5"] == 3
    assert share == 0.5


def test_summarise_missing_token():
    logits = torch.tensor([2.0, 1.0])
    row, _ = _summary([measure_pair(logits, *first_difference([0], [0, 1])),
                       measure_pair(logits, *first_difference([0, 0], [0]))])
    assert row["missing_tokens"] == 2
    assert row["largest_below_top"] == 1.0
    assert row["over_0_5"] == 1
    row, _ = _summary([])
    assert (row["measured"], row["largest_below_top"], row["over_0_5"]) == (0, None, 0)
