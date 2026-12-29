from collections import Counter

import pytest
import torch

import specdec
from specdec import HFModel, MarkovModel, StaticHFModel, generate_plain, generate_spec


torch.set_num_threads(1)


def transition(stay):
    states = torch.arange(8)
    p = torch.zeros(8, 8)
    p[states, states] = stay
    p[states, (states + 1) % 8] = 1 - stay
    return p


def distribution_distance(k, *, min_confidence=0.0, samples=512, draft_stay=None):
    p = transition(torch.linspace(0.52, 0.61, 8))
    if draft_stay is None:
        draft_stay = torch.linspace(0.01, 0.07, 8)
    q = transition(draft_stay)
    target, draft = MarkovModel(p.log()), MarkovModel(q.log())
    exact = {(0,): 1.0}
    for _ in range(6):
        exact = {
            (*prefix, token): prob * row_prob
            for prefix, prob in exact.items()
            for token, row_prob in enumerate(p[prefix[-1]].tolist())
            if row_prob
        }
    exact = {prefix[1:]: prob for prefix, prob in exact.items()}
    gen = torch.Generator().manual_seed(12000 + k)
    observed = Counter(
        tuple(generate_spec(target, draft, [0], 6, k, 1.0, gen, (),
                            min_confidence=min_confidence)[0])
        for _ in range(samples)
    )
    return 0.5 * sum(
        abs(observed[seq] / samples - exact.get(seq, 0))
        for seq in exact.keys() | observed.keys()
    )


# The exact distribution has 64 outcomes. Expected empirical TV is at most
# sqrt(63 / 512) / 2. Bounded differences gives a tail below 2e-6 at 0.29.
TV_LIMIT = 0.29


@pytest.mark.parametrize("k", [1, 2, 4])
def test_exact_sequence_distribution(k):
    assert distribution_distance(k) < TV_LIMIT


@pytest.mark.parametrize("stop_after_sampling", [False, True])
def test_early_stop_distribution(monkeypatch, stop_after_sampling):
    threshold = 0.55
    counts = Counter()
    accept = specdec.accept

    def verify(p, q, drafted, gen):
        if stop_after_sampling:
            # Discard the first low-probability sample and everything after it.
            # Verification now treats that position as the target bonus draw.
            for i, token in enumerate(drafted):
                if q[i, token] < threshold:
                    drafted = drafted[:i]
                    break
        counts[len(drafted)] += 1
        return accept(p, q, drafted, gen)

    monkeypatch.setattr(specdec, "accept", verify)
    distance = distribution_distance(
        2, min_confidence=0.0 if stop_after_sampling else threshold, samples=2048,
        draft_stay=torch.tensor([0.5, 0.58, 0.5] + [0.58] * 5),
    )
    assert counts[0] > 0 and counts[2] > 0
    if stop_after_sampling:
        assert distance >= 0.15
    else:
        assert distance < 0.15


def always_accept(p, q, drafted, gen):
    k = len(drafted)
    return k, torch.multinomial(p[k], 1, generator=gen).item()


def resample_target(p, q, drafted, gen):
    for i, token in enumerate(drafted):
        if torch.rand((), generator=gen) * q[i, token] >= p[i, token]:
            return i, torch.multinomial(p[i], 1, generator=gen).item()
    return always_accept(p, q, drafted, gen)


@pytest.mark.parametrize("broken_accept", [always_accept, resample_target])
def test_distribution_detector_rejects_mutations(monkeypatch, broken_accept):
    monkeypatch.setattr(specdec, "accept", broken_accept)
    assert distribution_distance(2) >= TV_LIMIT


@pytest.mark.parametrize("stay", [0.8, 0.2])
def test_greedy_markov(stay):
    target = MarkovModel(transition(0.8).log())
    draft = MarkovModel(transition(stay).log())
    gen = torch.Generator().manual_seed(0)
    plain, _ = generate_plain(target, [2, 3], 11, 0, gen, ())
    spec, stats = generate_spec(target, draft, [2, 3], 11, 4, 0, gen, ())
    assert spec == plain == [3] * 11
    assert stats["drafted"] > 0
    assert stats["accepted"] == (stats["drafted"] if stay > 0.5 else 0)


@pytest.mark.parametrize("max_new", [0, 1, 2, 4, 5, 9])
def test_token_limit(max_new):
    logits = transition(0.0).log()
    target, draft = MarkovModel(logits), MarkovModel(logits)
    gen = torch.Generator().manual_seed(1)
    expected = [i % 8 for i in range(1, max_new + 1)]
    assert generate_plain(target, [0], max_new, 0, gen, ())[0] == expected
    assert generate_spec(target, draft, [0], max_new, 4, 0, gen, ())[0] == expected


@pytest.mark.parametrize(("stay", "k", "eos", "expected", "accepted", "cached"), [
    (0.0, 4, 2, [1, 2], 2, (2, 2)),
    (0.0, 2, 3, [1, 2, 3], 2, (3, 2)),
    (1.0, 4, 1, [1], 0, (1, 1)),
])
def test_eos(stay, k, eos, expected, accepted, cached):
    target = MarkovModel(transition(0.0).log())
    draft = MarkovModel(transition(stay).log())
    gen = torch.Generator().manual_seed(2)
    plain, _ = generate_plain(target, [0], 16, 0, gen, {eos})
    spec, stats = generate_spec(target, draft, [0], 16, k, 0, gen, {eos})
    assert spec == plain == expected
    assert stats["rounds"] == 1
    assert stats["accepted"] == accepted
    assert (target.length, draft.length) == cached


class TrackedHF(HFModel):
    def __init__(self, model, change_at=None):
        super().__init__(model)
        self.change_at = change_at
        self.crops = []
        self.blocks = []

    def forward(self, new_ids):
        offset = self.length
        self.blocks.append(len(new_ids))
        logits = super().forward(new_ids)
        if self.change_at is not None and offset <= self.change_at < self.length:
            row = logits[self.change_at - offset]
            row[(row.argmax() + 1) % row.numel()] = torch.inf
        return logits

    def crop(self, n):
        before = self.length
        super().crop(n)
        self.crops.append((before, self.length))


@pytest.fixture
def qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(44)
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )).float()


@pytest.mark.parametrize("partial", [False, True])
def test_qwen3_kv_cache(partial, qwen3):
    model = qwen3
    prompt = [3, 7, 11, 9]
    length = len(prompt)
    target = TrackedHF(model)
    draft = TrackedHF(model, change_at=length if partial else None)
    gen = torch.Generator().manual_seed(3)
    gaps = []
    plain, _ = generate_plain(HFModel(model), prompt, 6, 0, gen, ())
    spec, stats = generate_spec(target, draft, prompt, 6, 2, 0, gen, (), logit_gaps=gaps)
    assert spec == plain
    assert len(gaps) == len(spec) and min(gaps) > 0
    assert len(target.blocks) == stats["rounds"]
    assert target.length == length + len(spec) - 1
    if partial:
        assert target.crops[1] == (length + 2, length + 1)
        assert draft.crops[1] == (length + 1, length + 1)
        assert draft.blocks[:2] == [1, 1]
    else:
        assert target.crops[1:] == [(length + 2, length + 2), (length + 5, length + 5)]
        assert draft.crops[1:] == [(length + 1, length + 1), (length + 4, length + 4)]
        assert draft.blocks == [1, 2, 1]
        assert stats["drafted"] == stats["accepted"] == 4


@pytest.mark.parametrize("partial", [False, True])
def test_static_qwen3_greedy(partial, qwen3, monkeypatch):
    target = StaticHFModel(qwen3, 16)
    draft = StaticHFModel(qwen3, 16)
    plain = StaticHFModel(qwen3, 16)
    eager = HFModel(qwen3)
    gen = torch.Generator().manual_seed(3)
    forward = draft.forward
    for prompt in ([3, 7, 11, 9], [5]):
        expected, _ = generate_plain(eager, prompt, 6, 0, gen, ())
        assert generate_plain(plain, prompt, 6, 0, gen, ())[0] == expected

        def propose(ids):
            logits = forward(ids)
            if partial and draft.length == len(prompt) + 1:
                row = logits[-1]
                row[(row.argmax() + 1) % row.numel()] = torch.inf
            return logits

        monkeypatch.setattr(draft, "forward", propose)
        actual, stats = generate_spec(target, draft, prompt, 6, 2, 0, gen, ())
        assert actual == expected
        if partial:
            assert 0 < stats["accepted"] < stats["drafted"]
        else:
            assert stats["accepted"] == stats["drafted"] == 4


def test_static_qwen3_confidence(qwen3, monkeypatch):
    target = StaticHFModel(qwen3, 16)
    draft = StaticHFModel(qwen3, 16)
    prompt = [3, 7, 11, 9]
    gen = torch.Generator().manual_seed(3)
    expected, _ = generate_plain(HFModel(qwen3), prompt, 8, 0, gen, ())
    prefill, forward = draft.prefill, draft.forward
    blocks = []

    def propose(ids):
        blocks.append(ids.tolist())
        logits = forward(ids)
        return logits * (0 if len(blocks) in (1, 2, 4) else 1000)

    monkeypatch.setattr(draft, "prefill", lambda ids: prefill(ids) * 0)
    monkeypatch.setattr(draft, "forward", propose)
    actual, stats = generate_spec(target, draft, prompt, 8, 2, 0, gen, (),
                                  min_confidence=0.5)
    assert actual == expected
    assert blocks == [[token] for token in expected[:6]]
    assert stats["drafted"] == stats["accepted"] == 3
    assert target.length == len(prompt) + len(actual) - 1


@torch.inference_mode()
def test_static_qwen3_crop_masks_stale_tokens(qwen3):
    model = StaticHFModel(qwen3, 8)
    fresh = StaticHFModel(qwen3, 8)
    prefix, replacement = torch.tensor([3, 7]), torch.tensor([17, 21])
    model.prefill(torch.tensor([3, 7, 11, 9, 12, 6]))
    model.crop(len(prefix))
    fresh.prefill(prefix)
    torch.testing.assert_close(model.forward(replacement), fresh.forward(replacement))


@torch.inference_mode()
def test_static_qwen3_capacity(qwen3):
    model = StaticHFModel(qwen3, 4)
    with pytest.raises(ValueError, match="max_len=4"):
        model.prefill(torch.tensor([1, 2, 3, 4, 5]))
    assert model.length == 0
    model.prefill(torch.tensor([1, 2, 3]))
    model.forward(torch.tensor([4]))
    with pytest.raises(ValueError, match="max_len=4"):
        model.forward(torch.tensor([5]))
    assert model.length == 4


@torch.inference_mode()
def test_static_qwen3_padding(qwen3, monkeypatch):
    calls = []

    def compile_eager(logits, **kwargs):
        def run(ids, positions, keep):
            calls.append((len(ids), positions.tolist()))
            return logits(ids, positions, keep)
        return run

    monkeypatch.setattr(torch, "compile", compile_eager)
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None, raising=False)
    padded = StaticHFModel(qwen3, 12, (4, 2))
    eager = StaticHFModel(qwen3, 12)
    prefix = torch.tensor([3, 7])
    torch.testing.assert_close(padded.prefill(prefix), eager.prefill(prefix))
    assert not calls
    for block in (torch.tensor([17]), torch.tensor([21, 6, 5]), torch.arange(1, 6)):
        torch.testing.assert_close(padded.forward(block), eager.forward(block))
        assert padded.length == eager.length
    assert calls == [(2, [2, 3]), (4, [3, 4, 5, 6])]
    with pytest.raises(ValueError, match="13 tokens > max_len=12"):
        padded.forward(torch.tensor([8]))
    assert padded.length == 11


@pytest.mark.parametrize("temperature", [0.8, 1.0])
def test_rounded_softmax_proposal(monkeypatch, temperature):
    # The largest FP32 draw makes the old test reject a valid proposal even
    # though every element of the rounded target is <= the draft.
    draft = torch.zeros((2, 2), dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(31)
    token = torch.multinomial(torch.tensor([0.5, 0.5]), 1, generator=gen).item()
    target = draft.clone()
    target[:, token] = -2**-24 * temperature
    monkeypatch.setattr(torch, "rand", lambda k, **kw: torch.full((k,), 1 - 2**-24))
    tokens, stats = generate_spec(MarkovModel(target), MarkovModel(draft), [0], 2, 1,
                                  temperature, gen.manual_seed(31), ())
    assert tokens[0] == token
    assert len(tokens) == 2 and stats["accepted"] == 1


def test_rejection_uses_normalized_residual(monkeypatch):
    # Both raw differences are nonpositive. After normalization the first
    # token is the only positive residual, and the second must be rejected.
    p = torch.tensor([[0.5, 0.25], [0., 1.]])
    q = torch.tensor([[0.5, 0.5]])
    monkeypatch.setattr(torch, "rand", lambda k, **kw: torch.full((k,), 0.9))
    for seed in range(12):
        assert specdec.accept(p, q, [1], torch.Generator().manual_seed(seed)) == (0, 0)


def test_impossible_proposal_zero_residual():
    p = torch.tensor([[1., 0.], [0., 1.]])
    assert specdec.accept(p, p[:1], [1], torch.Generator().manual_seed(31)) == (0, 0)
