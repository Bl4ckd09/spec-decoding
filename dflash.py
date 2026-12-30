from inspect import signature

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP, Qwen3RMSNorm, Qwen3RotaryEmbedding, repeat_kv, rotate_half,
)

from specdec import StaticHFModel, _clock, _greedy_block, _inputs, _prob, accept


BLOCK_SIZE = 16


def _compile(fn):
    return torch.compile(fn, mode="reduce-overhead", fullgraph=True, dynamic=False)


def _rotate(x, rope):
    cos, sin = rope
    return x * cos + rotate_half(x) * sin


class _Attention(nn.Module):
    def __init__(self, config, max_len, device, dtype):
        super().__init__()
        self.head_dim = config.head_dim
        self.groups = config.num_attention_heads // config.num_key_value_heads
        h, d = config.hidden_size, self.head_dim
        q, kv = config.num_attention_heads * d, config.num_key_value_heads * d
        self.q_proj = nn.Linear(h, q, bias=config.attention_bias)
        self.k_proj = nn.Linear(h, kv, bias=config.attention_bias)
        self.v_proj = nn.Linear(h, kv, bias=config.attention_bias)
        self.o_proj = nn.Linear(q, h, bias=config.attention_bias)
        self.q_norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
        shape = (1, config.num_key_value_heads, max_len, d)
        self.register_buffer("keys", torch.zeros(shape, device=device, dtype=dtype), persistent=False)
        self.register_buffer("values", torch.zeros_like(self.keys), persistent=False)

    def _heads(self, projected):
        return projected.view(1, projected.shape[0], -1, self.head_dim).transpose(1, 2)

    def cache_context(self, context, positions, rope):
        keys = _rotate(self.k_norm(self._heads(self.k_proj(context))), rope)
        self.keys.index_copy_(2, positions, keys)
        self.values.index_copy_(2, positions, self._heads(self.v_proj(context)))

    def forward(self, x, rope, visible):
        q = _rotate(self.q_norm(self._heads(self.q_proj(x))), rope)
        k = _rotate(self.k_norm(self._heads(self.k_proj(x))), rope)
        v = self._heads(self.v_proj(x))
        width = visible.shape[-1] - k.shape[2]
        keys = repeat_kv(torch.cat((self.keys[:, :, :width], k), dim=2), self.groups)
        values = repeat_kv(torch.cat((self.values[:, :, :width], v), dim=2), self.groups)
        attended = F.scaled_dot_product_attention(q, keys, values, attn_mask=visible)
        return self.o_proj(attended.transpose(1, 2).reshape(x.shape[0], -1))


class _Layer(nn.Module):
    def __init__(self, config, max_len, device, dtype):
        super().__init__()
        self.self_attn = _Attention(config, max_len, device, dtype)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, rope, visible):
        x = x + self.self_attn(self.input_layernorm(x), rope, visible)
        return x + self.mlp(self.post_attention_layernorm(x))


class DFlashDraft(nn.Module):
    block_size = BLOCK_SIZE
    context_size = BLOCK_SIZE

    def __init__(self, config, target_model, max_len, *, compile=False, _weights_device=None):
        super().__init__()
        self.device, dtype = target_model.device, target_model.dtype
        self.max_len = max_len
        self.length = 0
        self.target_layer_ids, mask_id = self._layout(config)
        size = self.block_size
        # Keep the shared target weights outside the draft checkpoint namespace.
        self._io = (target_model.model.embed_tokens, target_model.lm_head)
        h = config.hidden_size
        with torch.device(_weights_device or self.device):
            self.fc = nn.Linear(len(self.target_layer_ids) * h, h, bias=False)
            self.hidden_norm = Qwen3RMSNorm(h, eps=config.rms_norm_eps)
            self.norm = Qwen3RMSNorm(h, eps=config.rms_norm_eps)
            self.layers = nn.ModuleList(
                _Layer(config, max_len, self.device, dtype) for _ in range(config.num_hidden_layers)
            )
        if _weights_device is None:
            self.to(dtype=dtype)
        positions = torch.arange(max_len + size, device=self.device)
        rotary = Qwen3RotaryEmbedding(config, device=self.device)
        cos, sin = rotary(self.layers[0].self_attn.keys, positions[None])
        self.register_buffer("_cos", cos[:, None], persistent=False)
        self.register_buffer("_sin", sin[:, None], persistent=False)
        self.register_buffer("_positions", positions[:max_len], persistent=False)
        self.register_buffer("_context_offsets", positions[:self.context_size], persistent=False)
        self.register_buffer("_offsets", positions[:size], persistent=False)
        self.register_buffer("_visible_block", torch.ones_like(self._offsets, dtype=torch.bool),
                             persistent=False)
        self.register_buffer("_masks", torch.full_like(self._offsets[1:], mask_id),
                             persistent=False)
        self._compiled = _compile(self.forward) if compile else None

    def _layout(self, config):
        if config.block_size != self.block_size or config.use_sliding_window:
            raise ValueError("DFlash requires a 16-token block and full attention")
        return tuple(config.dflash_config["target_layer_ids"]), config.dflash_config["mask_token_id"]

    @classmethod
    def from_pretrained(cls, path, target_model, max_len, *, compile=False):
        from pathlib import Path

        from safetensors.torch import load_file

        path = Path(path)
        config = Qwen3Config.from_pretrained(path, local_files_only=True)
        draft = cls(config, target_model, max_len, compile=compile, _weights_device="meta")
        draft._load_checkpoint(load_file(path / "model.safetensors"), target_model)
        return draft.eval()

    def _load_checkpoint(self, weights, target_model):
        self.load_state_dict({name: value.to(device=self.device, dtype=target_model.dtype)
                              for name, value in weights.items()}, strict=True, assign=True)

    def _rope(self, positions):
        return self._cos.index_select(2, positions), self._sin.index_select(2, positions)

    def prefill(self, features):
        self.length = 0
        self.append(features)

    def append(self, features):
        n = features.shape[0]
        if self.length + n > self.max_len:
            raise ValueError("DFlash draft cache capacity exceeded")
        if n:
            positions = self._positions[self.length:self.length + n]
            rope = self._rope(positions)
            context = self.hidden_norm(self.fc(features))
            for layer in self.layers:
                layer.self_attn.cache_context(context, positions, rope)
            self.length += n

    def forward(self, seed, features, context_positions, block_positions, *, width=None):
        embed, lm_head = self._io
        hidden = self._backbone(embed, seed, features, context_positions, block_positions, width=width)
        return lm_head(self.norm(hidden[1:]))

    def _backbone(self, embed, seed, features, context_positions, block_positions, *, width=None):
        x = embed(torch.cat((seed, self._masks)))
        context = self.hidden_norm(self.fc(features))
        context_rope = self._rope(context_positions)
        block_rope = self._rope(block_positions)
        visible = torch.cat((self._positions[:width] < block_positions[0], self._visible_block))[None, :]
        for layer in self.layers:
            layer.self_attn.cache_context(context, context_positions, context_rope)
            x = layer(x, block_rope, visible)
        return x

    def propose(self, seed, features):
        return self._run_proposal(seed, features)

    def _run_proposal(self, seed, features, *sampling):
        n, context = features.shape[0], self.context_size
        if n > context or self.length + context > self.max_len:
            raise ValueError("Draft cache capacity exceeded or context block too long")
        end = self.length + n
        # Padding may overwrite only uncommitted slots. The mask hides those slots.
        args = (seed, F.pad(features, (0, 0, 0, context - n)),
                self._context_offsets + self.length, self._offsets + end, *sampling)
        if self._compiled is None:
            output = self(*args, width=end)
        else:
            torch.compiler.cudagraph_mark_step_begin()
            output = self._compiled(*args)
            output = tuple(t.clone() for t in output) if isinstance(output, tuple) else output.clone()
        self.length = end
        return output


def _cache_keyword(layer):
    # Some decoder versions accept unknown kwargs and silently skip cache updates.
    params = signature(layer.forward).parameters
    for name in ("past_key_values", "past_key_value"):
        if name in params:
            return name
    raise TypeError("Decoder layer has no explicit KV cache argument")


class _PrefixCache:
    """Keep writes in the static cache but expose only the occupied prefix."""

    def __init__(self, cache, width):
        self.cache = cache
        self.width = width

    def update(self, *args, **kwargs):
        keys, values = self.cache.update(*args, **kwargs)
        return keys[:, :, :self.width], values[:, :, :self.width]


class DFlashTarget(StaticHFModel):
    def __init__(self, model, target_layer_ids, max_len, *, compile=False, block_size=BLOCK_SIZE):
        super().__init__(model, max_len, (1,) if compile else ())
        self.target_layer_ids = tuple(target_layer_ids)
        self.block_size = block_size
        self._cache_keyword = _cache_keyword(model.model.layers[0])
        self._verify_compiled = _compile(self._with_features) if compile else None

    def _with_features(self, ids, positions, prefill=False, *, width=None):
        decoder = self.model.model
        hidden = decoder.embed_tokens(ids[None])
        position_ids = positions[None]
        rope = decoder.rotary_emb(hidden, position_ids)
        visible = self._positions[:width] <= positions[:, None]
        mask = visible[None, None]
        if self.model.config._attn_implementation == "eager":
            mask = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill_(
                ~mask, torch.finfo(hidden.dtype).min)
        cache = self.cache if width is None else _PrefixCache(self.cache, width)
        cache_arg = {self._cache_keyword: cache}
        features = {}
        for i, layer in enumerate(decoder.layers):
            hidden = layer(hidden, attention_mask=mask, position_ids=position_ids,
                           cache_position=positions, position_embeddings=rope,
                           use_cache=True, **cache_arg)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            if i in self.target_layer_ids:
                features[i] = hidden
        hidden = decoder.norm(hidden)
        if len(decoder.layers) - 1 in self.target_layer_ids:
            features[len(decoder.layers) - 1] = hidden
        logits = self.model.lm_head(hidden[:, -1:] if prefill else hidden)[0]
        if prefill:
            logits = logits[0]
        return logits, torch.cat([features[i][0] for i in self.target_layer_ids], dim=-1)

    def prefill_with_features(self, ids):
        end = self.length + ids.numel()
        if end > self.max_len:
            raise ValueError("DFlash target cache capacity exceeded")
        result = self._with_features(ids, self._positions[self.length:end], prefill=True, width=end)
        self.length = end
        return result

    def verify(self, ids, block_size=None):
        n = ids.numel()
        size = self.block_size if block_size is None else block_size
        cache_end = self.length + size
        if not 1 <= n <= size or cache_end > self.max_len:
            raise ValueError("DFlash target cache capacity exceeded or invalid verification block")
        if self._verify_compiled is None:
            end = self.length + n
            logits, features = self._with_features(ids, self._positions[self.length:end], width=end)
        else:
            args = (F.pad(ids, (0, size - n)), self._positions[self.length:cache_end])
            torch.compiler.cudagraph_mark_step_begin()
            logits, features = self._verify_compiled(*args)
            logits, features = logits[:n].clone(), features[:n].clone()
        self.length += n
        return logits, features


def generate_dflash(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids,
                    *, accepted_per_round=None):
    def sample(seed, features, count, temperature, gen):
        logits = draft.propose(seed, features)[:count]
        if temperature == 0:
            return logits.argmax(dim=-1), None
        q = _prob(logits, temperature)
        return torch.multinomial(q, 1, generator=gen).squeeze(1), q

    return _generate(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids,
                     sample, BLOCK_SIZE - 1, accepted_per_round)


@torch.inference_mode()
def _generate(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids,
              sample, max_k, accepted_per_round):
    ids = _inputs(target, prompt_ids, max_new, temperature)
    if not 1 <= k <= max_k or draft.device != ids.device:
        raise ValueError(f"k must be between 1 and {max_k} and both models must use the same device")
    stats = dict(drafted=0, accepted=0, rounds=0, seconds=0.0, prefill_seconds=0.0)
    if max_new == 0:
        return [], stats
    start = _clock(ids.device)
    target.crop(0)
    logits, features = target.prefill_with_features(ids)
    draft.prefill(features)
    features = features[:0]
    decode = _clock(ids.device)
    seed = (logits.argmax().reshape(1) if temperature == 0 else
            torch.multinomial(_prob(logits, temperature), 1, generator=gen))
    tokens = [seed.item()]
    while len(tokens) < max_new and tokens[-1] not in eos_ids:
        count = min(k, max_new - len(tokens) - 1)
        if count:
            proposed, q = sample(seed, features, count, temperature, gen)
            block = torch.cat((seed, proposed))
        else:
            block = seed
            proposed = seed[:0]
        logits, features = target.verify(block)
        if temperature == 0:
            n, emitted = _greedy_block(logits, proposed)
        else:
            p = _prob(logits, temperature)
            n, token = accept(p, q if count else p[:0], proposed, gen)
            emitted = proposed[:n].tolist() + [token]
        for i, value in enumerate(emitted):
            if value in eos_ids:
                emitted = emitted[:i + 1]
                break
        accepted = min(n, len(emitted))
        stats["drafted"] += count
        stats["accepted"] += accepted
        stats["rounds"] += 1
        if accepted_per_round is not None:
            accepted_per_round.append(accepted)
        tokens.extend(emitted)
        # The anchor and accepted proposals have target features. The last emitted
        # token is pending and may be a correction, a bonus, or an accepted EOS.
        target.crop(ids.numel() + len(tokens) - 1)
        features = features[:len(emitted)]
        seed = seed.new_tensor([emitted[-1]])
    stats.update(seconds=_clock(ids.device) - decode, prefill_seconds=decode - start)
    return tokens, stats
