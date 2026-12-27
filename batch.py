import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

from dflash import _compile, _rotate
from dspark import BLOCK_SIZE, VERIFY_BLOCK_SIZE


def _write(cache, positions, states):
    index = positions[:, None, :, None].expand_as(states)
    cache.scatter_(2, index, states.to(dtype=cache.dtype))


class RowCache:
    def __init__(self, layers, batch, kv_heads, max_len, head_dim, device, dtype):
        self.max_len = max_len
        shape = (batch, kv_heads, max_len, head_dim)
        self.key_cache, self.value_cache = [], []
        for _ in range(layers):
            keys = torch.zeros(shape, device=device, dtype=dtype)
            values = torch.zeros_like(keys)
            torch._dynamo.mark_static_address(keys)
            torch._dynamo.mark_static_address(values)
            self.key_cache.append(keys)
            self.value_cache.append(values)

    def update(self, key, value, layer_idx, cache_kwargs):
        positions = cache_kwargs["cache_position"]
        keys, values = self.key_cache[layer_idx], self.value_cache[layer_idx]
        _write(keys, positions, key)
        _write(values, positions, value)
        return keys, values

    def get_seq_length(self, layer_idx=0):
        return self.max_len

    def get_max_cache_shape(self):
        return self.max_len


class BatchTarget:
    def __init__(self, model, target_layer_ids, batch, max_len, compile=False):
        self.model = model.eval()
        self.device = model.device
        self.batch = batch
        self.max_len = max_len
        self.target_layer_ids = tuple(target_layer_ids)
        config = model.config.get_text_config(decoder=True)
        head_dim = config.head_dim or config.hidden_size // config.num_attention_heads
        kv_heads = config.num_key_value_heads or config.num_attention_heads
        self.cache = RowCache(
            config.num_hidden_layers, batch, kv_heads, max_len, head_dim,
            self.device, model.dtype,
        )
        self._slots = torch.arange(max_len, device=self.device)
        self._legacy_layers = not hasattr(model.model.layers[0], "attention_type")
        self._compiled = _compile(self._with_features) if compile else None

    def load_row(self, row, static_cache, length):
        src = (
            zip(static_cache.key_cache, static_cache.value_cache)
            if hasattr(static_cache, "key_cache") else
            ((layer.keys, layer.values) for layer in static_cache.layers)
        )
        for keys, values, (src_k, src_v) in zip(
            self.cache.key_cache, self.cache.value_cache, src,
        ):
            keys[row, :, :length] = src_k[0, :, :length]
            values[row, :, :length] = src_v[0, :, :length]

    def _with_features(self, ids, positions):
        decoder = self.model.model
        hidden = decoder.embed_tokens(ids)
        rope = decoder.rotary_emb(hidden, positions)
        visible = self._slots <= positions[:, :, None]
        mask = visible[:, None]
        if self.model.config._attn_implementation == "eager":
            mask = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill_(
                ~mask, torch.finfo(hidden.dtype).min)
        cache_arg = {"past_key_value" if self._legacy_layers else "past_key_values": self.cache}
        features = {}
        for i, layer in enumerate(decoder.layers):
            hidden = layer(hidden, attention_mask=mask, position_ids=positions,
                           cache_position=positions, position_embeddings=rope,
                           use_cache=True, **cache_arg)
            if self._legacy_layers:
                hidden = hidden[0]
            if i in self.target_layer_ids:
                features[i] = hidden
        hidden = decoder.norm(hidden)
        last = len(decoder.layers) - 1
        if last in self.target_layer_ids:
            features[last] = hidden
        logits = self.model.lm_head(hidden)
        return logits, torch.cat([features[i] for i in self.target_layer_ids], dim=-1)

    def step(self, ids, positions):
        if self._compiled is None:
            return self._with_features(ids, positions)
        torch.compiler.cudagraph_mark_step_begin()
        logits, features = self._compiled(ids, positions)
        return logits.clone(), features.clone()


class BatchDraft:
    def __init__(self, draft, batch, compile=False):
        self.draft = draft
        self.batch = batch
        self.device = draft.device
        attn = draft.layers[0].self_attn
        shape = (batch, attn.keys.shape[1], draft.max_len, attn.head_dim)
        self.keys, self.values = [], []
        for _ in draft.layers:
            keys = torch.zeros(shape, device=self.device, dtype=attn.keys.dtype)
            values = torch.zeros_like(keys)
            torch._dynamo.mark_static_address(keys)
            torch._dynamo.mark_static_address(values)
            self.keys.append(keys)
            self.values.append(values)
        self._slots = draft._positions
        self._compiled = _compile(self._propose) if compile else None

    def load_row(self, row):
        for keys, values, layer in zip(self.keys, self.values, self.draft.layers):
            keys[row] = layer.self_attn.keys[0]
            values[row] = layer.self_attn.values[0]

    def _rope(self, positions):
        draft = self.draft
        return draft._cos[0, 0][positions][:, None], draft._sin[0, 0][positions][:, None]

    def _heads(self, projected, head_dim):
        return projected.view(self.batch, projected.shape[1], -1, head_dim).transpose(1, 2)

    def _cache_context(self, attn, context, positions, rope, keys, values):
        rotated = _rotate(attn.k_norm(self._heads(attn.k_proj(context), attn.head_dim)), rope)
        _write(keys, positions, rotated)
        _write(values, positions, self._heads(attn.v_proj(context), attn.head_dim))

    def _attend(self, attn, x, rope, visible, keys, values):
        q = _rotate(attn.q_norm(self._heads(attn.q_proj(x), attn.head_dim)), rope)
        k = _rotate(attn.k_norm(self._heads(attn.k_proj(x), attn.head_dim)), rope)
        v = self._heads(attn.v_proj(x), attn.head_dim)
        keys = repeat_kv(torch.cat((keys, k), dim=2), attn.groups)
        values = repeat_kv(torch.cat((values, v), dim=2), attn.groups)
        attended = F.scaled_dot_product_attention(q, keys, values, attn_mask=visible)
        return attn.o_proj(attended.transpose(1, 2).reshape(self.batch, x.shape[1], -1))

    def _propose(self, seeds, features, lengths):
        draft = self.draft
        context_positions = lengths[:, None] + draft._context_offsets
        block_positions = lengths[:, None] + VERIFY_BLOCK_SIZE + draft._offsets
        ids = torch.cat((seeds[:, None], draft._masks.expand(self.batch, -1)), dim=1)
        hidden = draft.embed_tokens(ids)
        context = draft.hidden_norm(draft.fc(features))
        context_rope = self._rope(context_positions)
        block_rope = self._rope(block_positions)
        visible = torch.cat((
            self._slots < block_positions[:, :1],
            draft._visible_block.expand(self.batch, BLOCK_SIZE),
        ), dim=1)[:, None, None]
        for i, layer in enumerate(draft.layers):
            attn = layer.self_attn
            self._cache_context(attn, context, context_positions, context_rope,
                                self.keys[i], self.values[i])
            hidden = hidden + self._attend(
                attn, layer.input_layernorm(hidden), block_rope, visible,
                self.keys[i], self.values[i],
            )
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        base_logits = draft.lm_head(draft.norm(hidden))
        previous = seeds
        tokens, corrected = [], []
        for base in base_logits.unbind(1):
            logits = base + draft.markov_head.markov_w2(draft.markov_head.markov_w1(previous))
            previous = logits.argmax(-1)
            tokens.append(previous)
            corrected.append(logits)
        return torch.stack(tokens, 1), torch.stack(corrected, 1)

    def propose(self, seeds, features, lengths):
        if self._compiled is None:
            return self._propose(seeds, features, lengths)
        torch.compiler.cudagraph_mark_step_begin()
        tokens, logits = self._compiled(seeds, features, lengths)
        return tokens.clone(), logits.clone()
