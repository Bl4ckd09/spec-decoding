import torch
from torch import nn


def quantise_target(model, *, group_size=32, hqq=False):
    from torchao.quantization import Int4WeightOnlyConfig, quantize_

    quantised = 0

    def filter_fn(mod, fqn):
        nonlocal quantised
        hit = isinstance(mod, nn.Linear) and fqn != "lm_head"
        quantised += int(hit)
        return hit

    with torch.no_grad():
        quantize_(
            model,
            Int4WeightOnlyConfig(
                group_size=group_size,
                use_hqq=hqq,
                set_inductor_config=False,
            ),
            filter_fn,
        )

    expected = 7 * model.config.num_hidden_layers
    if quantised != expected:
        raise RuntimeError(f"Expected {expected} quantised layers, got {quantised}")
    return quantised
