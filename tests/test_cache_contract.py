import pytest
import torch

from batch import BatchTarget
from dflash import DFlashTarget
from parity_dspark import tiny_models


@pytest.mark.parametrize("batched", [False, True])
@torch.inference_mode()
def test_target_writes_and_reads_prefix(batched):
    model, config = tiny_models()
    ids = torch.tensor([3, 7, 11, 9, 5, 2])
    expected = model(ids[None], use_cache=False).logits[0, -1]
    if batched:
        target = BatchTarget(model, config.target_layer_ids, 1, 32)
        target.step(ids[None, :-1], torch.arange(5)[None])
        logits, _ = target.step(ids[None, -1:], torch.tensor([[5]]))
        for cache in (target.cache.key_cache, target.cache.value_cache):
            for layer in cache:
                assert layer[0, :, :6].abs().sum(dim=(0, 2)).gt(0).all()
                assert not layer[0, :, 6:].any()
        actual = logits[0, -1]
    else:
        target = DFlashTarget(model, config.target_layer_ids, 32)
        target.prefill_with_features(ids[:-1])
        logits, _ = target.verify(ids[-1:])
        actual = logits[-1]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_decoder_cannot_silently_swallow_cache():
    class UnknownLayer:
        def forward(self, hidden, **kwargs):
            return hidden

    from dflash import _cache_keyword
    with pytest.raises(TypeError, match="cache argument"):
        _cache_keyword(UnknownLayer())
