import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, StaticCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from grouped import MAX_QUERIES, grouped_attention, use_grouped_attention
from lookup import COPY_BLOCK, generate_copy
from probe_step import make_attention
from specdec import StaticHFModel


@pytest.mark.parametrize("n", [1, 5])
@pytest.mark.parametrize("floating", [False, True])
def test_grouped_matches_repeated_keys(n, floating):
    torch.manual_seed(0)
    query, key, value = torch.randn(1, 6, n, 8), torch.randn(1, 2, 12, 8), torch.randn(1, 2, 12, 8)
    visible = torch.arange(12) <= torch.arange(4, 4 + n)[:, None]
    mask = visible[None, None]
    if floating:
        mask = torch.zeros(mask.shape).masked_fill(~mask, torch.finfo(torch.float32).min)
    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key.repeat_interleave(3, 1), value.repeat_interleave(3, 1), attn_mask=mask)
    torch.testing.assert_close(grouped_attention(query, key, value, mask, 8 ** -0.5), expected)


@torch.inference_mode()
@pytest.mark.parametrize("kind", ["sdpa", "grouped"])
def test_window_matches_the_full_cache(monkeypatch, kind):
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=50, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=64)
    model = Qwen2ForCausalLM._from_config(config, attn_implementation="sdpa").eval()
    ids = torch.randint(0, 50, (1, 15))
    stock = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def run(attention):
        cache = StaticCache(config=config, max_cache_len=64, max_batch_size=1, device="cpu",
                            dtype=torch.float32)
        ALL_ATTENTION_FUNCTIONS["sdpa"] = stock
        model(ids[:, :10], past_key_values=cache, cache_position=torch.arange(10), use_cache=True)
        ALL_ATTENTION_FUNCTIONS["sdpa"] = attention
        try:
            return model(ids[:, 10:], past_key_values=cache, cache_position=torch.arange(10, 15),
                         use_cache=True).logits
        finally:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = stock

    calls = []
    inner = make_attention(kind, 32, stock)

    def attention(*args, **kwargs):
        calls.append(1)
        return inner(*args, **kwargs)

    torch.testing.assert_close(run(attention), run(stock), atol=1e-5, rtol=1e-5)
    assert len(calls) == 2


@torch.inference_mode()
def test_switched_model_gives_the_same_answers(monkeypatch):
    import grouped

    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=50, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=256)
    model = Qwen2ForCausalLM._from_config(config, attn_implementation="sdpa").eval()
    prompts = [torch.randint(0, 50, (n,)).tolist() for n in (9, 80)]

    def answers():
        return [generate_copy(StaticHFModel(model, 256), prompt, 60, set(), min_match=1)[0]
                for prompt in prompts]

    before = answers()
    lengths = []

    def counted(query, *args):
        lengths.append(query.shape[2])
        return grouped_attention(query, *args)

    monkeypatch.setattr(grouped, "grouped_attention", counted)
    use_grouped_attention(model)
    assert answers() == before
    # Steps use it, the 80-token prompt does not.
    assert 1 in lengths and max(lengths) <= COPY_BLOCK <= MAX_QUERIES
    with pytest.raises(ValueError, match="sdpa"):
        use_grouped_attention(model)
