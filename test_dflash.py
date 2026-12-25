from collections import Counter

import pytest
import torch
from safetensors.torch import save_file
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, rotate_half

import dflash
from dflash import BLOCK_SIZE, DFlashDraft, DFlashTarget, generate_dflash
from parity_dflash import tiny_models
from specdec import HFModel, MarkovModel, generate_plain


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def models():
    model, config = tiny_models()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        draft = DFlashDraft(config, model, max_len=64).eval()
    return model, config, draft


@torch.inference_mode()
def test_dflash_loads_checkpoint_strictly(models, tmp_path):
    model, config, draft = models
    config.save_pretrained(tmp_path)
    weights = draft.state_dict()
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    restored = DFlashDraft.from_pretrained(tmp_path, model, max_len=64)
    context = torch.ones(3, draft.fc.in_features)
    seed = torch.tensor([7])
    for wrapper in (draft, restored):
        wrapper.prefill(context)
    torch.testing.assert_close(
        restored.propose(seed, context[:1]), draft.propose(seed, context[:1]),
    )

    weights.pop("fc.weight")
    save_file(weights, path)
    with pytest.raises(RuntimeError, match=r"Missing key.*fc\.weight"):
        DFlashDraft.from_pretrained(tmp_path, model, max_len=64)


@pytest.mark.parametrize(
    ("k", "max_new", "eos_position"),
    [(1, 19, None), (4, 7, None), (15, 18, None), (15, 2, None),
     (8, 1, None), (4, 0, None), (4, 12, 0), (15, 18, 1)],
)
def test_dflash_greedy_matches_plain(models, k, max_new, eos_position):
    model, config, draft = models
    target = DFlashTarget(model, config.dflash_config["target_layer_ids"], 64)
    prompt = [3, 7, 11, 9]
    gen = torch.Generator().manual_seed(3)
    plain = HFModel(model)
    full, _ = generate_plain(plain, prompt, max_new, 0, gen, ())
    eos = () if eos_position is None else (full[eos_position],)
    expected, _ = generate_plain(plain, prompt, max_new, 0, gen, eos)
    rounds = []
    actual, stats = generate_dflash(
        target, draft, prompt, max_new, k, 0, gen, eos, accepted_per_round=rounds,
    )
    assert actual == expected
    assert len(rounds) == stats["rounds"]
    assert sum(rounds) == stats["accepted"]
    assert all(0 <= count <= k for count in rounds)
    if eos:
        assert actual[-1] == eos[0] and eos[0] not in actual[:-1]
    else:
        assert len(actual) == max_new


@torch.inference_mode()
def test_dflash_target_matches_hf_after_crop(models):
    model, config, _ = models
    layer_ids = config.dflash_config["target_layer_ids"]
    target = DFlashTarget(model, layer_ids, 64)
    prompt = torch.tensor([3, 7, 11, 9])

    def expected(ids):
        result = model(ids[None], output_hidden_states=True, use_cache=False)
        features = torch.cat([result.hidden_states[i + 1][0] for i in layer_ids], dim=-1)
        return result.logits[0], features

    logits, features = target.prefill_with_features(prompt)
    ref_logits, ref_features = expected(prompt)
    torch.testing.assert_close(logits, ref_logits[-1])
    torch.testing.assert_close(features, ref_features)
    assert target.length == len(prompt)
    target.prefill_with_features(prompt[:1])
    prompt = torch.cat((prompt, prompt[:1]))
    for size, commit in ((16, 2), (5, 1), (1, 1)):
        block = torch.arange(size) + 12
        logits, features = target.verify(block)
        ref_logits, ref_features = expected(torch.cat((prompt, block)))
        torch.testing.assert_close(logits, ref_logits[-size:])
        torch.testing.assert_close(features, ref_features[-size:])
        assert target.length == len(prompt) + len(block)
        prompt = torch.cat((prompt, block[:commit]))
        target.crop(len(prompt))
        assert target.length == len(prompt)


def _full_draft_logits(model, config, draft, seed, context):
    """Unpadded attention over all committed features and the current block."""
    ids = torch.full((BLOCK_SIZE,), config.dflash_config["mask_token_id"], dtype=torch.long)
    ids[:1] = seed
    hidden = model.model.embed_tokens(ids)
    context = draft.hidden_norm(draft.fc(context))
    positions = torch.arange(len(context) + BLOCK_SIZE)[None]
    rotary = Qwen3RotaryEmbedding(config)
    cos, sin = (t[0] for t in rotary(hidden, positions))

    def rotate(tensor, size):
        return tensor * cos[-size:] + rotate_half(tensor) * sin[-size:]

    heads_per_group = config.num_attention_heads // config.num_key_value_heads
    dim = config.head_dim
    for layer in draft.layers:
        attn = layer.self_attn
        noise = layer.input_layernorm(hidden)
        kv = torch.cat((context, noise))
        q = attn.q_norm(attn.q_proj(noise).reshape(BLOCK_SIZE, -1, dim)).transpose(0, 1)
        k = attn.k_norm(attn.k_proj(kv).reshape(len(kv), -1, dim)).transpose(0, 1)
        v = attn.v_proj(kv).reshape(len(kv), -1, dim).transpose(0, 1)
        q = rotate(q, BLOCK_SIZE)
        k = rotate(k, len(kv)).repeat_interleave(heads_per_group, dim=0)
        v = v.repeat_interleave(heads_per_group, dim=0)
        weights = (q @ k.transpose(-1, -2) * dim**-0.5).softmax(dim=-1)
        hidden = hidden + attn.o_proj((weights @ v).transpose(0, 1).reshape(BLOCK_SIZE, -1))
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return model.lm_head(draft.norm(hidden[1:]))


@torch.inference_mode()
def test_dflash_draft_cache_recomputes_committed_context(models):
    model, config, draft = models
    width = config.hidden_size * len(config.dflash_config["target_layer_ids"])
    rng = torch.Generator().manual_seed(19)
    for prompt_len, accepted_prefixes in ((21, (0, 1, 5, 16, 2)), (3, (0, 3))):
        context = torch.randn(prompt_len, width, generator=rng)
        draft.prefill(context)
        assert draft.length == len(context)
        for round_idx, size in enumerate(accepted_prefixes):
            fresh = torch.randn(BLOCK_SIZE, width, generator=rng)[:size]
            context = torch.cat((context, fresh))
            seed = torch.tensor([round_idx + 3])
            actual = draft.propose(seed, fresh)
            expected = _full_draft_logits(model, config, draft, seed, context)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            assert draft.length == len(context)


class _DistributionTarget(MarkovModel):
    def prefill_with_features(self, ids):
        return self.forward(ids)[-1], ids[:, None].float()

    def verify(self, ids):
        return self.forward(ids), ids[:, None].float()


class _DistributionDraft:
    device = torch.device("cpu")
    probs = torch.zeros(BLOCK_SIZE - 1, 6)
    probs[:, 5] = 1.0
    probs[1::2, 4:] = torch.tensor([0.3, 0.7])
    logits = probs.log()

    def prefill(self, features):
        self.length = len(features)

    def propose(self, seed, features):
        self.length += len(features)
        return self.logits


@pytest.mark.parametrize(("eos", "accepted"), [((), 2), ((2,), 1)])
def test_dflash_fully_accepted_block_respects_limits(eos, accepted):
    states = torch.arange(6)
    logits = torch.full((6, 6), -torch.inf)
    logits[states, (states + 1) % 6] = 0
    target = _DistributionTarget(logits)
    draft = _DistributionDraft()
    draft.logits = logits[(torch.arange(BLOCK_SIZE - 1) + 1) % 6]
    gen = torch.Generator().manual_seed(7)
    expected, _ = generate_plain(MarkovModel(logits), [0], 4, 0, gen, eos)
    actual, stats = generate_dflash(target, draft, [0], 4, 15, 0, gen, eos)
    assert actual == expected
    assert (stats["drafted"], stats["accepted"], stats["rounds"]) == (2, accepted, 1)
    assert target.length == len(actual)


def _distribution_distance():
    states = torch.arange(6)
    p = torch.zeros(6, 6)
    p[states, states % 5] = torch.linspace(0.25, 0.65, 6)
    p[states, (states + 1) % 5] = 0.875 - p[states, states % 5]
    p[:, 5] = 0.125
    exact = {(0,): 1.0}
    for _ in range(4):
        exact = {
            (*prefix, token): prob * transition
            for prefix, prob in exact.items()
            for token, transition in enumerate(p[prefix[-1]].tolist())
            if transition
        }
    exact = {prefix[1:]: prob for prefix, prob in exact.items()}
    target, draft = _DistributionTarget(p.log()), _DistributionDraft()
    gen = torch.Generator().manual_seed(702)
    samples = 1536
    observed = Counter(
        tuple(generate_dflash(target, draft, [0], 4, 2, 1.0, gen, ())[0])
        for _ in range(samples)
    )
    return 0.5 * sum(
        abs(observed[seq] / samples - exact.get(seq, 0.0))
        for seq in exact.keys() | observed.keys()
    )


# Expected empirical TV is at most sqrt(80 / 1536) / 2, about 0.114.
TV_LIMIT = 0.17


def test_dflash_exact_sequence_distribution():
    assert _distribution_distance() < TV_LIMIT


def test_dflash_distribution_rejects_always_accept(monkeypatch):
    def always_accept(p, q, drafted, gen):
        n = len(drafted)
        return n, torch.multinomial(p[n], 1, generator=gen).item()

    monkeypatch.setattr(dflash, "accept", always_accept)
    # The mutation always emits token 5 second. The target does so only 1/8 of the time.
    assert _distribution_distance() >= 0.875 - 1e-6 > TV_LIMIT
