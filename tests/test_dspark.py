from collections import Counter

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, rotate_half

from dflash import DFlashTarget
from dspark import BLOCK_SIZE, VERIFY_BLOCK_SIZE, DSparkDraft, generate_dspark
from parity_dspark import ROPE_THETA, tiny_models
from specdec import HFModel, MarkovModel, _prob, generate_plain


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
        draft = DSparkDraft(config, model, max_len=64).eval()
    return model, config, draft


@torch.inference_mode()
def test_dspark_loads_checkpoint_strictly_and_applies_rope_theta(models, tmp_path, capsys):
    model, config, draft = models
    config.save_pretrained(tmp_path)
    weights = draft.state_dict()
    path = tmp_path / "model.safetensors"
    save_file(weights, path)

    restored = DSparkDraft.from_pretrained(tmp_path, model, max_len=64)
    out = capsys.readouterr().out
    assert "DSpark embed_tokens: kept checkpoint weights" in out
    assert "DSpark lm_head: kept checkpoint weights" in out
    assert restored.embed_tokens is not model.model.embed_tokens
    assert restored.lm_head is not model.lm_head

    # Verify rope_parameters.rope_theta (1_000_000) was applied, not default 10_000.
    positions = torch.arange(64 + BLOCK_SIZE)[None]
    expected_cfg = Qwen3Config.from_dict(config.to_dict())
    expected_cfg.rope_theta = ROPE_THETA
    exp_cos, exp_sin = Qwen3RotaryEmbedding(expected_cfg)(restored.layers[0].self_attn.keys, positions)
    torch.testing.assert_close(restored._cos, exp_cos[:, None])
    torch.testing.assert_close(restored._sin, exp_sin[:, None])
    default_cfg = Qwen3Config.from_dict(config.to_dict())
    default_cfg.rope_theta = 10_000.0
    default_cos, _ = Qwen3RotaryEmbedding(default_cfg)(restored.layers[0].self_attn.keys, positions)
    assert not torch.allclose(restored._cos, default_cos[:, None])

    context = torch.ones(3, draft.fc.in_features)
    seed = torch.tensor([7])
    for wrapper in (draft, restored):
        wrapper.prefill(context)
    actual_tokens, actual_logits = restored.propose(seed, context[:1])
    expected_tokens, expected_logits = draft.propose(seed, context[:1])
    torch.testing.assert_close(actual_tokens, expected_tokens)
    torch.testing.assert_close(actual_logits, expected_logits)

    # Identical embed_tokens / lm_head weights should share the target's modules.
    shared_weights = dict(weights)
    shared_weights["embed_tokens.weight"] = model.model.embed_tokens.weight.clone()
    shared_weights["lm_head.weight"] = model.lm_head.weight.clone()
    save_file(shared_weights, path)
    shared = DSparkDraft.from_pretrained(tmp_path, model, max_len=64)
    out = capsys.readouterr().out
    assert "DSpark embed_tokens: shared target weights" in out
    assert "DSpark lm_head: shared target weights" in out
    assert shared.embed_tokens is model.model.embed_tokens
    assert shared.lm_head is model.lm_head

    # Missing keys (including confidence_head and markov_head) must fail strictly.
    for missing_key in ("confidence_head.proj.weight", "markov_head.markov_w2.weight"):
        broken = dict(weights)
        broken.pop(missing_key)
        save_file(broken, path)
        with pytest.raises(RuntimeError, match=r"Missing key.*" + missing_key.replace(".", r"\.")):
            DSparkDraft.from_pretrained(tmp_path, model, max_len=64)


@pytest.mark.parametrize(
    ("k", "max_new", "eos_position"),
    [(1, 19, None), (4, 7, None), (5, 11, None), (7, 18, None), (7, 2, None),
     (7, 1, None), (4, 0, None), (4, 12, 0), (7, 18, 1)],
)
def test_dspark_greedy_matches_plain(models, k, max_new, eos_position):
    model, config, draft = models
    target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    prompt = [3, 7, 11, 9]
    gen = torch.Generator().manual_seed(3)
    plain = HFModel(model)
    full, _ = generate_plain(plain, prompt, max_new, 0, gen, ())
    eos = () if eos_position is None else (full[eos_position],)
    expected, _ = generate_plain(plain, prompt, max_new, 0, gen, eos)
    rounds = []
    actual, stats = generate_dspark(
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


def _full_dspark_proposal(config, draft, seed, context):
    """Unpadded attention over all committed features plus all 7 Markov steps."""
    ids = torch.full((BLOCK_SIZE,), config.mask_token_id, dtype=torch.long)
    ids[:1] = seed
    hidden = draft.embed_tokens(ids)
    context = draft.hidden_norm(draft.fc(context))
    positions = torch.arange(len(context) + BLOCK_SIZE)[None]
    rope_cfg = Qwen3Config.from_dict(config.to_dict())
    rope_cfg.rope_theta = ROPE_THETA
    cos, sin = (t[0] for t in Qwen3RotaryEmbedding(rope_cfg)(hidden, positions))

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

    base_logits = draft.lm_head(draft.norm(hidden))
    previous = seed
    tokens, corrected = [], []
    for base in base_logits.unbind():
        logits = base + draft.markov_head.markov_w2(draft.markov_head.markov_w1(previous))[0]
        previous = logits.argmax().reshape(1)
        tokens.append(previous)
        corrected.append(logits)
    return torch.cat(tokens), torch.stack(corrected)


@torch.inference_mode()
def test_dspark_draft_cache_recomputes_committed_context(models):
    _, config, draft = models
    width = config.hidden_size * len(config.target_layer_ids)
    rng = torch.Generator().manual_seed(19)
    for prompt_len, accepted_prefixes in ((21, (0, 1, 5, VERIFY_BLOCK_SIZE, 2)), (3, (0, 3))):
        context = torch.randn(prompt_len, width, generator=rng)
        draft.prefill(context)
        assert draft.length == len(context)
        for round_idx, size in enumerate(accepted_prefixes):
            fresh = torch.randn(VERIFY_BLOCK_SIZE, width, generator=rng)[:size]
            context = torch.cat((context, fresh))
            seed = torch.tensor([round_idx + 3])
            actual_tokens, actual_logits = draft.propose(seed, fresh)
            expected_tokens, expected_logits = _full_dspark_proposal(config, draft, seed, context)
            torch.testing.assert_close(actual_tokens, expected_tokens)
            torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-5, atol=1e-6)
            assert draft.length == len(context)


class _DistributionTarget(MarkovModel):
    def __init__(self, logits, feature_width):
        super().__init__(logits)
        self.feature_width = feature_width

    def prefill_with_features(self, ids):
        return self.forward(ids)[-1], torch.zeros(len(ids), self.feature_width)

    def verify(self, ids):
        return self.forward(ids), torch.zeros(len(ids), self.feature_width)


def _distribution_draft():
    kwargs = dict(
        vocab_size=7, hidden_size=8, intermediate_size=16,
        num_attention_heads=2, num_key_value_heads=2, head_dim=4,
        tie_word_embeddings=False,
    )
    target = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=1, **kwargs)).float().eval()
    config = Qwen3Config(
        num_hidden_layers=1, block_size=BLOCK_SIZE, target_layer_ids=[0],
        mask_token_id=6, markov_rank=4, markov_head_type="vanilla", num_anchors=1,
        enable_confidence_head=False,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA}, **kwargs,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        draft = DSparkDraft(config, target, max_len=32).eval()
    with torch.no_grad():
        # Flat base logits so the Markov bias dominates the proposal distribution.
        draft.lm_head.weight.zero_()
        draft.markov_head.markov_w1.weight.zero_()
        draft.markov_head.markov_w1.weight[:, 0] = 1.0
        draft.markov_head.markov_w2.weight.zero_()
        draft.markov_head.markov_w2.weight[5, 0] = 3.0
        draft.markov_head.markov_w2.weight[6, 0] = -10.0
    return draft


@pytest.mark.parametrize(("eos", "accepted"), [((), 7), ((2,), 1)])
def test_dspark_fully_accepted_block_respects_limits(eos, accepted):
    states = torch.arange(6)
    logits = torch.full((7, 7), -torch.inf)
    logits[states, (states + 1) % 6] = 0.0
    kwargs = dict(
        vocab_size=7, hidden_size=8, intermediate_size=16,
        num_attention_heads=2, num_key_value_heads=2, head_dim=4,
        tie_word_embeddings=False,
    )
    dummy = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=1, **kwargs)).float().eval()
    cfg = Qwen3Config(
        num_hidden_layers=1, block_size=BLOCK_SIZE, target_layer_ids=[0],
        mask_token_id=6, markov_rank=6, markov_head_type="vanilla", num_anchors=1,
        enable_confidence_head=False,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA}, **kwargs,
    )
    draft = DSparkDraft(cfg, dummy, max_len=32).eval()
    with torch.no_grad():
        draft.lm_head.weight.zero_()
        draft.markov_head.markov_w1.weight.zero_()
        draft.markov_head.markov_w1.weight[:6] = torch.eye(6)
        draft.markov_head.markov_w2.weight.zero_()
        draft.markov_head.markov_w2.weight[:6] = torch.roll(torch.eye(6), shifts=1, dims=0) * 10.0

    target = _DistributionTarget(logits, draft.fc.in_features)
    gen = torch.Generator().manual_seed(7)
    max_new = 12 if not eos else 4
    expected, _ = generate_plain(MarkovModel(logits), [0], max_new, 0, gen, eos)
    actual, stats = generate_dspark(target, draft, [0], max_new, 7, 0, gen, eos)
    assert actual == expected
    if eos:
        assert (stats["drafted"], stats["accepted"], stats["rounds"]) == (2, accepted, 1)
    else:
        # Round 1 drafts 7 and accepts all 7 (emitting 8 tokens -> 8 committed features in round 2).
        assert stats["accepted"] >= 7
        assert stats["rounds"] == 2
    assert target.length == len(actual)


def _distribution_distance(temperature):
    states = torch.arange(6)
    p = torch.zeros(7, 7)
    p[states, states % 5] = torch.linspace(0.25, 0.65, 6)
    p[states, (states + 1) % 5] = 0.875 - p[states, states % 5]
    p[:6, 5] = 0.125
    logits = p.log()
    probs = _prob(logits, temperature)
    exact = {(0,): 1.0}
    for _ in range(4):
        exact = {
            (*prefix, token): prob * transition
            for prefix, prob in exact.items()
            for token, transition in enumerate(probs[prefix[-1]].tolist())
            if transition
        }
    exact = {prefix[1:]: prob for prefix, prob in exact.items()}
    draft = _distribution_draft()
    target = _DistributionTarget(logits, draft.fc.in_features)
    gen = torch.Generator().manual_seed(702)
    samples = 1536
    observed = Counter(
        tuple(generate_dspark(target, draft, [0], 4, 2, temperature, gen, ())[0])
        for _ in range(samples)
    )
    return 0.5 * sum(
        abs(observed[seq] / samples - exact.get(seq, 0.0))
        for seq in exact.keys() | observed.keys()
    )


# Expected empirical TV is at most sqrt(80 / 1536) / 2, about 0.114.
TV_LIMIT = 0.17


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_dspark_exact_sequence_distribution(temperature):
    assert _distribution_distance(temperature) < TV_LIMIT


def test_dspark_greedy_tied_logits_uses_drafted_token(monkeypatch):
    draft = _distribution_draft()
    tied_logits = torch.full((BLOCK_SIZE, 7), -10.0)
    tied_logits[:, (1, 2)] = 0.0
    prob_pick = _prob(tied_logits[:1], 0).argmax(dim=-1).item()
    drafted_token = 2 if prob_pick == 1 else 1
    drafted_tokens = torch.full((BLOCK_SIZE,), drafted_token, dtype=torch.long)
    def tied_proposal(seed, features, noise=None, *, return_logits=True):
        return (drafted_tokens, tied_logits) if return_logits else drafted_tokens

    monkeypatch.setattr(draft, "propose", tied_proposal)

    target_logits = torch.full((7, 7), -10.0)
    target_logits[:, prob_pick] = 0.0
    target = _DistributionTarget(target_logits, draft.fc.in_features)
    gen = torch.Generator().manual_seed(0)
    expected, _ = generate_plain(MarkovModel(target_logits), [0], 6, 0, gen, ())
    actual, _ = generate_dspark(target, draft, [0], 6, 4, 0, gen, ())
    assert actual == expected

