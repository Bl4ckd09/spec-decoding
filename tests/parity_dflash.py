import argparse
import importlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from dflash import BLOCK_SIZE, DFlashDraft


def tiny_models():
    kwargs = dict(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(44)
        target = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=3, **kwargs)).float().eval()
    config = Qwen3Config(
        num_hidden_layers=2, num_target_layers=3, block_size=BLOCK_SIZE,
        dflash_config={"target_layer_ids": [0, 2], "mask_token_id": 31},
        **kwargs,
    )
    return target, config


def load_reference(folder):
    if (folder / "dflash_ref").is_dir():
        folder = folder / "dflash_ref"
    spec = spec_from_file_location(
        "_dflash_reference", folder / "__init__.py",
        submodule_search_locations=[str(folder)],
    )
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return importlib.import_module(f"{spec.name}.dflash").DFlashDraftModel


@torch.inference_mode()
def compare(reference_folder):
    target, config = tiny_models()
    config._attn_implementation = "eager"
    torch.manual_seed(17)
    reference = load_reference(reference_folder)(config).float().eval()
    draft = DFlashDraft(config, target, max_len=64).eval()
    draft.load_state_dict(reference.state_dict(), strict=True)

    rng = torch.Generator().manual_seed(25)
    width = config.hidden_size * len(config.dflash_config["target_layer_ids"])
    prompt = torch.randn(21, width, generator=rng)
    draft.prefill(prompt)
    cache = DynamicCache()
    mask_id = config.dflash_config["mask_token_id"]
    errors = []
    end = len(prompt)
    for committed, seed_token in ((0, 3), (4, 7), (10, 11)):
        fresh = torch.randn(committed, width, generator=rng)
        end += committed
        seed = torch.tensor([seed_token])
        ids = torch.full((1, BLOCK_SIZE), mask_id, dtype=torch.long)
        ids[0, :1] = seed
        features = fresh if committed else prompt
        hidden = reference(
            target_hidden=features[None], noise_embedding=target.model.embed_tokens(ids),
            position_ids=torch.arange(cache.get_seq_length(), end + BLOCK_SIZE)[None],
            past_key_values=cache, use_cache=True, is_causal=False,
        )
        cache.crop(end)
        expected = target.lm_head(hidden[:, 1:])[0]
        actual = draft.propose(seed, fresh)
        errors.append((actual - expected).abs().max())
    return torch.stack(errors).max().item()


def main():
    parser = argparse.ArgumentParser(description="Compare DFlash draft logits with the local reference")
    parser.add_argument("reference_folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    error = compare(args.reference_folder.resolve())
    print(f"Largest absolute draft logit difference: {error:.8g}")
    if not error < 1e-4:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
