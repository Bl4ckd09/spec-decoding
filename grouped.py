"""Grouped-query attention that does not copy keys and values for every query head."""
import torch

# Longer inputs, such as a whole prompt, use the stock kernel, which needs less memory.
MAX_QUERIES = 64


def grouped_attention(query, key, value, mask, scaling):
    batch, heads, n, dim = query.shape
    groups, window = key.shape[1], key.shape[2]
    rows = heads // groups * n
    scores = query.reshape(batch, groups, rows, dim) @ key.transpose(-1, -2) * scaling
    scores = scores.view(batch, groups, heads // groups, n, window)
    # Transformers masks are boolean (True = visible) or additive, shaped (batch, 1, n, window).
    mask = mask[:, :, None]
    if mask.dtype.is_floating_point:
        scores = scores + mask
    else:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.float().softmax(-1).to(value.dtype).view(batch, groups, rows, window)
    return (weights @ value).view(batch, heads, n, dim)


def use_grouped_attention(model):
    """Switch a loaded sdpa model to grouped attention for short steps."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if model.config._attn_implementation != "sdpa":
        raise ValueError(f"Expected an sdpa model, got {model.config._attn_implementation}")
    stock = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
        if attention_mask is None or query.shape[2] > MAX_QUERIES:
            return stock(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
        out = grouped_attention(query, key, value, attention_mask[..., :key.shape[2]], scaling)
        return out.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS.register("grouped", attention)
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    except ImportError:
        pass  # Older versions build an additive mask for any unknown name.
    else:
        ALL_MASK_ATTENTION_FUNCTIONS.register("grouped", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.config._attn_implementation = "grouped"
    return model
