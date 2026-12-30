import json
import sys
from collections import Counter
from pathlib import Path

import pytest

import modal_arrivals
from arrival_evidence import validated_runs
import report_arrivals
from report_arrivals import summarize, summarize_record


def _prompt(arrival, start, first, finish, gap, tokens=4):
    return dict(arrival_seconds=arrival, start_seconds=start, first_token_seconds=first,
                finish_seconds=finish, max_gap_seconds=gap, tokens=tokens)


def _run(seed, kind, prompts, total, prefill, rounds, row_rounds, arrivals):
    return dict(rate=0.4, seed=seed, kind=kind, arrivals=arrivals, prompt_indices=[0, 1],
                outputs=[[1] * row["tokens"] for row in prompts],
                stats=dict(total_seconds=total, prefill_seconds=prefill, rounds=rounds,
                           row_rounds=row_rounds, prompts=prompts))


def _record():
    arrivals0 = [0.0, 0.2]
    arrivals1 = [0.0, 0.4]
    return dict(rate=0.4, n=2, runs=[
        _run(0, "plain",
             [_prompt(0.0, 0.0, 0.1, 0.5, 0.05), _prompt(0.2, 0.3, 0.4, 0.9, 0.07)],
             2.0, 0.4, 4, 8, arrivals0),
        _run(0, "spec",
             [_prompt(0.0, 0.0, 0.1, 0.4, 0.04), _prompt(0.2, 0.25, 0.3, 0.7, 0.06)],
             1.0, 0.2, 2, 4, arrivals0),
        _run(1, "spec",
             [_prompt(0.0, 0.0, 0.2, 0.6, 0.08), _prompt(0.4, 0.5, 0.6, 1.0, 0.10)],
             1.0, 0.2, 2, 4, arrivals1),
        _run(1, "plain",
             [_prompt(0.0, 0.0, 0.2, 0.8, 0.09), _prompt(0.4, 0.6, 0.7, 1.2, 0.11)],
             2.0, 0.4, 4, 8, arrivals1),
    ])


def test_report_hand_checked():
    got = summarize_record(_record())
    # ttft from arrival, both seeds: 0.1, 0.2, 0.2, 0.3
    assert got["plain"]["first_token"][0] == pytest.approx(0.2)
    assert got["plain"]["first_token"][1] == pytest.approx(0.285)
    # full from arrival: 0.5, 0.7, 0.8, 0.8
    assert got["plain"]["full_answer"][0] == pytest.approx(0.75)
    assert got["plain"]["full_answer"][1] == pytest.approx(0.8)
    assert got["plain"]["max_gap"][0] == pytest.approx(0.08)
    assert got["plain"]["max_gap"][1] == pytest.approx(0.107)
    assert got["plain"]["mean_wait"] == pytest.approx(0.075)
    assert got["plain"]["tok_s"] == pytest.approx(4.0)
    assert got["plain"]["mean_active_rows"] == pytest.approx(2.0)
    assert got["plain"]["prefill_share"] == pytest.approx(0.2)
    assert got["plain"]["seed_full_answer"][0] == pytest.approx(0.6)
    assert got["plain"]["seed_full_answer"][1] == pytest.approx(0.8)
    assert got["spec"]["tok_s"] == pytest.approx(8.0)
    assert got["spec"]["seed_full_answer"][0] == pytest.approx(0.45)
    assert got["spec"]["seed_full_answer"][1] == pytest.approx(0.6)


def test_missing_run_raises(tmp_path):
    record = _record()
    record["runs"] = record["runs"][:3]
    (tmp_path / "r0.4.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="missing"):
        summarize(tmp_path)


def test_different_arrivals_raise(tmp_path):
    record = _record()
    record["runs"][1]["stats"]["prompts"][1]["arrival_seconds"] = 0.3
    record["runs"][1]["arrivals"] = [0.0, 0.3]
    (tmp_path / "r0.4.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="arrivals"):
        summarize(tmp_path)


def test_summary_file(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "r0.4.json").write_text(json.dumps(_record()))
    output = tmp_path / "out"
    monkeypatch.setattr(report_arrivals, "RESULTS", output)
    monkeypatch.setattr(sys, "argv", ["report_arrivals.py", str(folder)])
    report_arrivals.main()
    saved = json.loads((output / "arrivals_summary.json").read_text())
    assert saved[0]["plain"]["tok_s"] == pytest.approx(4.0)
    assert "4.00" in capsys.readouterr().out


def test_make_arrivals_and_requests():
    first = modal_arrivals.make_arrivals(8, 0.8, 0)
    assert first[0] == 0.0
    assert first == modal_arrivals.make_arrivals(8, 0.8, 0)
    assert first == sorted(first)
    assert first != modal_arrivals.make_arrivals(8, 0.8, 1)
    prompts = list(range(48))
    requests = modal_arrivals.make_requests(prompts, 96, 0)
    assert requests == modal_arrivals.make_requests(prompts, 96, 0)
    assert Counter(requests) == Counter({i: 2 for i in range(48)})
    modal_arrivals._validate("0.4,0.8,1.6", 96)
    with pytest.raises(ValueError, match="rates"):
        modal_arrivals.main(rates="0")
    with pytest.raises(ValueError, match="n"):
        modal_arrivals.main(n=0)


def test_small_batches_by_hand():
    arrivals = [0.0, 0.2]
    record = dict(rate=0.4, n=2, slots=2, sizes=[1, 2], runs=[])
    finish = {"plain": (4.0, 4.2), "plain-small": (2.0, 2.2), "spec": (2.0, 2.2),
              "spec-small": (1.0, 3.2)}
    for seed, kind in report_arrivals.SIZE_RUNS:
        run = _run(seed, kind, [_prompt(a, a, a + 0.1, f, 0.1) for a, f in zip(arrivals, finish[kind])],
                   5.0, 0.2, 4, 4, arrivals)
        if kind.endswith("-small"):
            run["stats"].update(slot_rounds=6, moves=1)
        record["runs"].append(run)
    got = summarize_record(record)
    assert got["plain-small"]["against_fixed"] == dict(
        median_speedup=pytest.approx(2.0), requests=4, faster=4, outputs_differ=0)
    assert got["spec-small"]["against_fixed"]["faster"] == 2
    assert got["spec-small"]["mean_batch"] == pytest.approx(1.5)
    assert "against_fixed" not in got["spec"]
    report_arrivals._show([got])
    record["runs"][3]["arrivals"] = [0.0, 0.3]
    with pytest.raises(ValueError, match="different arrivals"):
        summarize_record(record)


def test_size_runs_match_benchmark():
    assert report_arrivals.SIZE_RUNS == modal_arrivals.SIZE_RUNS
    assert modal_arrivals.SIZES[-1] == modal_arrivals.SLOTS


@pytest.mark.parametrize("fault", ["empty", "lost", "extra", "short", "bad_id", "reordered",
                                   "bad_n", "both_short", "bad_slots", "negative_moves"])
def test_reject_incomplete_compaction_comparisons(fault):
    folder = Path(__file__).parents[1] / "results" / "arrivals-small-grouped-20261229T092924Z-10bcb7bf"
    record = json.loads((folder / "r0.4.json").read_text())
    comparison = summarize_record(record)["plain-small"]["against_fixed"]
    assert (comparison["requests"], comparison["outputs_differ"]) == (192, 120)
    small = record["runs"][1]
    outputs = small["outputs"]
    if fault == "empty":
        small["outputs"] = []
    elif fault == "lost":
        outputs.pop()
    elif fault == "extra":
        outputs.append(outputs[0])
    elif fault == "short":
        outputs[0].pop()
    elif fault == "bad_id":
        outputs[0][0] = -1
    elif fault == "reordered":
        small["prompt_indices"].reverse()
    elif fault == "bad_n":
        record["n"] += 1
    elif fault == "both_short":
        for run in record["runs"]:
            for key in ("outputs", "prompt_indices", "arrivals"):
                run[key].pop()
            run["stats"]["prompts"].pop()
    elif fault == "bad_slots":
        small["stats"]["slot_rounds"] = 0
    elif fault == "negative_moves":
        small["stats"]["moves"] = -1
    with pytest.raises(ValueError):
        summarize_record(record)


def test_gap_replay_requires_matching_corpus():
    record = _record()
    validated_runs(record, prompt_count=2)
    with pytest.raises(ValueError, match="corpus"):
        validated_runs(record, prompt_count=1)
