"""Greedy verification must agree with the one-hot reference without sampling."""

import pytest
import torch

import dflash
import dspark
import lookup
import specdec


@pytest.mark.parametrize("k", [0, 1, 7, 15])
def test_every_rejection_position_matches_one_hot(k):
    gen = torch.Generator().manual_seed(5)
    logits = torch.randn(k + 1, 11, generator=gen)
    logits[0] = 0  # Target tie, including the no-proposal case.
    p = specdec._prob(logits, 0)
    for prefix in range(k + 1):
        ids = logits[:k].argmax(-1)
        if prefix < k:
            ids[prefix] = (ids[prefix] + 1) % 11
        q = torch.nn.functional.one_hot(ids, 11).float()
        n, token = specdec.accept(p, q, ids, gen)
        assert n == prefix
        assert specdec._greedy_block(logits, ids) == (n, ids[:n].tolist() + [token])


class Target(specdec.MarkovModel):
    max_len = 128

    def prefill_with_features(self, ids):
        return self.forward(ids)[-1], ids[:, None].float()

    def verify(self, ids):
        return self.forward(ids), ids[:, None].float()


class Draft:
    device = torch.device("cpu")
    context_size = 16
    sample = dspark.DSparkDraft.sample

    def prefill(self, features):
        pass

    def propose(self, seed, features, noise=None, *, return_logits=True):
        # Propose the next seven tokens. Force rejection at position three.
        ids = (seed + torch.arange(1, 8)) % 16
        ids[3] = (ids[3] + 1) % 16
        return (ids, torch.eye(16)[ids]) if return_logits else ids


class FlashDraft(Draft):
    def propose(self, seed, features):
        return super().propose(seed, features)[1]


@pytest.mark.parametrize("generate", [specdec.generate_spec, dflash.generate_dflash,
                                      dspark.generate_dspark, lookup.generate_lookup])
def test_greedy_no_probability_or_rng(monkeypatch, generate):
    def forbidden(*args, **kwargs):
        pytest.fail("greedy verification allocated probabilities or sampled")

    for module in (specdec, dflash, dspark):
        monkeypatch.setattr(module, "_prob", forbidden)
    monkeypatch.setattr(torch, "multinomial", forbidden)
    monkeypatch.setattr(torch, "zeros_like", forbidden)
    logits = torch.eye(16).roll(1, dims=1)
    gen = torch.Generator().manual_seed(1)
    before = gen.get_state()
    if generate is specdec.generate_spec:
        draft = specdec.MarkovModel(logits)
    else:
        draft = FlashDraft() if generate is dflash.generate_dflash else Draft()
    tokens, stats = generate(Target(logits), draft, [0], 10, 7, 0, gen, ())
    assert tokens == list(range(1, 11))
    assert stats["accepted"] == (8 if generate is specdec.generate_spec else 6)
    assert torch.equal(before, gen.get_state())
