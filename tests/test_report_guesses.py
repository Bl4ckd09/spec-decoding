import pytest

from report_guesses import summarize_record


def _run(k, seconds, row_rounds):
    # Two outputs of 50 tokens each: 100 tokens, 98 of them from decode rounds.
    return dict(kind="plain" if k is None else "spec", k=k, outputs=[[3 if k == 3 else 1] * 50, [2] * 50],
                stats=dict(prompts=[dict(tokens=50)] * 2, total_seconds=seconds, row_rounds=row_rounds))


def test_report_hand_checked():
    record = dict(batch=2, requests=2, runs=[
        _run(None, 2.0, 98), _run(3, 1.0, 49), _run(7, 4.0, 49),
        _run(7, 4.0, 49), _run(3, 0.5, 49), _run(None, 1.0, 98),
    ], compare={"3": dict(spec_runs_equal=True, n_differ=1, max_logit_gap=0.25), "7": dict(spec_runs_equal=True, n_differ=0, max_logit_gap=None)})
    plain, three, seven = summarize_record(record, price=3.6)
    assert [plain["k"], three["k"], seven["k"]] == [None, 3, 7]
    assert plain["total_tok_s"] == (75.0, [50.0, 100.0])
    assert three["total_tok_s"] == (150.0, [100.0, 200.0])
    assert plain["speedup"] == 1.0
    assert three["speedup"] == pytest.approx(2.0)
    assert seven["speedup"] == pytest.approx(1 / 3)
    assert plain["tokens_per_round_per_row"] == pytest.approx(1.0)
    assert three["tokens_per_round_per_row"] == pytest.approx(2.0)
    assert (three["n_differ"], three["max_logit_gap"]) == (1, 0.25)
    assert (seven["n_differ"], seven["max_logit_gap"]) == (0, None)
    # $3.60 an hour is $0.001 a second, and 1M tokens at 25 tok/s take 40000 s.
    assert seven["dollars_per_million_tokens"] == pytest.approx(40.0)
