import pytest
import torch

import modal_copy_probe
import report_copy
from dflash import DFlashTarget
from dspark import DSparkDraft, generate_dspark
from parity_dspark import tiny_models


STEP_MS = dict(check_8=8.0, check_17=17.0, check_33=33.0, draft=1.0, plain=0.5)


def test_find_copy_no_match():
    assert report_copy.find_copy([1, 2, 3, 4, 5], 2, 16) == []


def test_find_copy_tie_latest_wins():
    tokens = [1, 2, 9, 1, 2, 8, 1, 2]
    assert report_copy.find_copy(tokens, 2, 16) == [8, 1, 2]


def test_find_copy_longest_wins():
    tokens = [5, 6, 7, 8, 1, 5, 6, 7]
    assert report_copy.find_copy(tokens, 2, 16) == [8, 1, 5, 6, 7]


def test_find_copy_no_lookahead():
    tokens = [1, 2, 3, 4, 1, 2]
    got = report_copy.find_copy(tokens, 2, 16)
    assert got == [3, 4, 1, 2]
    assert len(got) == len(tokens) - 2
    assert report_copy.find_copy([4, 5, 6, 4], 2, 8) == []


def test_find_copy_overlap_with_current_end():
    tokens = [7, 7, 7, 7]
    assert report_copy.find_copy(tokens, 2, 8) == [7]


def test_edit_prompt():
    problem = dict(instruction="Rename foo to bar.", before="def foo():\n    return 1")
    assert modal_copy_probe.edit_prompt(problem) == (
        "Edit the code below as instructed. Return the complete edited code in one "
        "code block, with no explanation.\n"
        "\n"
        "Instruction: Rename foo to bar.\n"
        "\n"
        "```python\n"
        "def foo():\n"
        "    return 1\n"
        "```"
    )


def test_simulate_limit0_hand_accept_at():
    problem = dict(
        prompt_ids=[1, 2, 3],
        answer_ids=[4, 5, 6, 7, 8],
        accept_at=[2, 0, 0, 1, 0],
    )
    got = report_copy.simulate(problem, STEP_MS, 4, 0)
    # t=0 accept 2, emit 3 -> t=3; t=3 accept 1, emit 2 -> end. Two DSpark rounds.
    assert got["rounds"] == 2
    assert got["copy_rounds"] == 0
    assert got["copied_tokens"] == 0
    assert got["ms"] == pytest.approx(2 * (8.0 + 1.0))


def test_simulate_end_of_answer():
    one = dict(prompt_ids=[1, 2], answer_ids=[3], accept_at=[0])
    assert report_copy.simulate(one, STEP_MS, 4, 0)["rounds"] == 0
    problem = dict(
        prompt_ids=[1, 2, 3],
        answer_ids=[4, 5, 6],
        accept_at=[7, 7, 0],
    )
    got = report_copy.simulate(problem, STEP_MS, 4, 0)
    # remaining after first token is 2; accept_at 7 caps at 2, one round finishes.
    assert got["rounds"] == 1
    last = dict(prompt_ids=[1], answer_ids=[2, 3], accept_at=[0, 0])
    assert report_copy.simulate(last, STEP_MS, 4, 0)["rounds"] == 1


def test_simulate_copy_and_draft_catch_up():
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    answer = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99, 100]
    problem = dict(
        prompt_ids=prompt,
        answer_ids=answer,
        accept_at=[0] * len(answer),
    )
    got = report_copy.simulate(problem, STEP_MS, 2, 16)
    # t=0 seed 1: no copy, DSpark accept 0, emit 1. cost 8+1, draft_seen=0
    # t=1 seed 2: copy of prompt prefix, accept 8 (3..10), emit 9. cost 17
    # t=10 seed 99: unread 10, DSpark passes=2, accept 0, emit 1. cost 8+2
    assert got["rounds"] == 3
    assert got["copy_rounds"] == 1
    assert got["copied_tokens"] == 8
    assert got["copied_run_tokens"] == 9
    assert got["ms"] == pytest.approx((8.0 + 1.0) + 17.0 + (8.0 + 2.0))


@torch.inference_mode()
@pytest.mark.parametrize("max_new", [1, 2, 7, 8, 19])
def test_accept_at_limit0_matches_generate_dspark(max_new):
    model, config = tiny_models()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        draft = DSparkDraft(config, model, max_len=64).eval()
    target = DFlashTarget(model, config.target_layer_ids, 64, block_size=8)
    prompt = [3, 7, 11, 9]
    gen = torch.Generator().manual_seed(3)
    rounds = []
    answer, stats = generate_dspark(
        target, draft, prompt, max_new, 7, 0, gen, (), accepted_per_round=rounds,
    )
    counts = modal_copy_probe.accept_at(target, draft, prompt, answer)
    problem = dict(prompt_ids=prompt, answer_ids=answer, accept_at=counts)
    sim = report_copy.simulate(problem, STEP_MS, 4, 0)
    assert len(counts) == len(answer)
    assert all(0 <= value <= 7 for value in counts)
    assert sim["rounds"] == stats["rounds"]
    assert len(rounds) == stats["rounds"]
