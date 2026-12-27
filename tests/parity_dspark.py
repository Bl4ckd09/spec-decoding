import argparse
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from dspark import BLOCK_SIZE, DSparkDraft

ROPE_THETA = 1_000_000.0


def tiny_models():
    kwargs = dict(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(44)
        target = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=3, **kwargs)).float().eval()
    config = Qwen3Config(
        num_hidden_layers=2, block_size=BLOCK_SIZE, target_layer_ids=[0, 2],
        mask_token_id=31, markov_rank=8, markov_head_type="vanilla", num_anchors=1,
        enable_confidence_head=True, confidence_head_with_markov=True,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA}, **kwargs,
    )
    return target, config


def load_reference(folder):
    # The package initializers also load newer model families. Only import the
    # Qwen3 inference code and the modules that it actually depends on.
    packages = ("deepspec", "deepspec.modeling", "deepspec.modeling.dspark",
                "deepspec.modeling.dspark.qwen3", "deepspec.utils")
    names = set(sys.modules)
    attention_name = "torch.nn.attention"
    flex_name = f"{attention_name}.flex_attention"
    try:
        for name in packages:
            package = ModuleType(name)
            package.__path__ = [str(folder.joinpath(*name.split(".")))]
            sys.modules[name] = package
        try:
            import_module(flex_name)
        except ModuleNotFoundError as exc:
            if exc.name not in (attention_name, flex_name):
                raise
            # Torch 2.2 lacks flex attention. The eager backbone never builds
            # the training mask; fail explicitly if that changes.
            def create_block_mask(*args, **kwargs):
                raise RuntimeError("The parity check only supports eager reference attention")

            if attention_name not in sys.modules:
                attention = ModuleType(attention_name)
                attention.__path__ = []
                sys.modules[attention_name] = attention
            flex = ModuleType(flex_name)
            flex.create_block_mask = create_block_mask
            sys.modules[flex_name] = flex
            sys.modules[attention_name].flex_attention = flex
        return import_module("deepspec.modeling.dspark.qwen3.modeling").Qwen3DSparkModel
    finally:
        for name in set(sys.modules) - names:
            if name in (attention_name, flex_name) or name == "deepspec" or name.startswith("deepspec."):
                del sys.modules[name]


@torch.inference_mode()
def compare(reference_folder):
    target, config = tiny_models()
    reference_config = Qwen3Config.from_dict(config.to_dict())
    # Older Transformers consumes rope_theta directly rather than rope_parameters.
    reference_config.rope_theta = ROPE_THETA
    reference_config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        reference = load_reference(reference_folder)(reference_config).float().eval()
        draft = DSparkDraft(config, target, max_len=64).eval()
    draft.load_state_dict(reference.state_dict(), strict=True)

    rng = torch.Generator().manual_seed(25)
    width = config.hidden_size * len(config.target_layer_ids)
    prompt = torch.randn(21, width, generator=rng)
    draft.prefill(prompt)
    cache = DynamicCache()
    errors = []
    end = len(prompt)
    for committed, seed_token in ((0, 3), (1, 7), (4, 11), (7, 13)):
        fresh = torch.randn(committed, width, generator=rng)
        end += committed
        seed = torch.tensor([seed_token])
        ids = torch.full((1, BLOCK_SIZE), config.mask_token_id, dtype=torch.long)
        ids[0, 0] = seed_token
        hidden = reference._forward_backbone(
            target_hidden_states=(fresh if committed else prompt)[None],
            noise_embedding=reference.embed_tokens(ids),
            position_ids=torch.arange(cache.get_seq_length(), end + BLOCK_SIZE)[None],
            past_key_values=cache, use_cache=True,
        )
        cache.crop(end)
        expected_tokens, expected_logits = reference.sample_draft_tokens(
            reference.compute_logits(hidden), first_prev_token_ids=seed,
            hidden_states=hidden, temperature=0.0,
        )
        tokens, logits = draft.propose(seed, fresh)
        torch.testing.assert_close(tokens, expected_tokens[0])
        errors.append((logits - expected_logits[0]).abs().max())
    return torch.stack(errors).max().item()


def main():
    parser = argparse.ArgumentParser(description="Compare DSpark proposals with the local DeepSpec reference")
    parser.add_argument("reference_folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    error = compare(args.reference_folder.resolve())
    print(f"Largest absolute corrected draft logit difference: {error:.8g}")
    if not error < 1e-4:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
