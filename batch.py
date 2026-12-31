from math import isfinite
from time import perf_counter, sleep

import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

from dflash import _PrefixCache, _cache_keyword, _compile, _rotate
from dspark import BLOCK_SIZE, VERIFY_BLOCK_SIZE
from grouped import grouped_attention

PREFILL_ROWS = (1, 4, 8, 16)
PREFILL_LENGTH = 64


def _write(cache, positions, states):
    rows = torch.arange(states.shape[0], device=cache.device)[:, None, None]
    heads = torch.arange(cache.shape[1], device=cache.device)[None, :, None]
    cache.index_put_((rows, heads, positions[:, None, :]), states.to(dtype=cache.dtype))


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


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
        # A smaller batch uses the first rows of the cache.
        rows = key.shape[0]
        _write(self.key_cache[layer_idx], positions, key)
        _write(self.value_cache[layer_idx], positions, value)
        return self.key_cache[layer_idx][:rows], self.value_cache[layer_idx][:rows]

    def get_seq_length(self, layer_idx=0):
        return self.max_len

    def get_max_cache_shape(self):
        return self.max_len


class _PrefillCache:
    def __init__(self, cache, rows, length):
        self.cache = cache
        self.rows = rows
        self.length = length

    def update(self, key, value, layer_idx, cache_kwargs):
        keys, values = self.cache.key_cache[layer_idx], self.cache.value_cache[layer_idx]
        keys[self.rows, :, :self.length] = key.to(dtype=keys.dtype)
        values[self.rows, :, :self.length] = value.to(dtype=values.dtype)
        return key, value

    def get_seq_length(self, layer_idx=0):
        return 0

    def get_max_cache_shape(self):
        return self.length


def _short_width(width, capacity, compiled):
    if type(width) is not int or not 0 <= width < capacity:
        raise ValueError("short_width must be zero or smaller than cache capacity")
    if width and not compiled:
        raise ValueError("short_width requires compiled decoding")
    return width


def _graph_width(required, short):
    # None selects the full cache. Only the scheduler knows the live length on CPU.
    return short if short and required is not None and required <= short else None


class BatchTarget:
    def __init__(self, model, target_layer_ids, batch, max_len, compile=False, sizes=(), checks=1,
                 short_width=0):
        self.short_width = _short_width(short_width, max_len, compile)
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
        self._cache_keyword = _cache_keyword(model.model.layers[0])
        if compile:
            # The wrappers share one PyTorch limit, and each size has a plain graph and one per check width.
            config = torch._dynamo.config
            graphs = (1 + checks) * len({*sizes, batch}) * (2 if short_width else 1)
            # Target and draft each compile one prefill graph per PREFILL_ROWS entry.
            config.cache_size_limit = max(config.cache_size_limit, graphs + 2 * len(PREFILL_ROWS))
        self._compiled = ({size: _compile(self._with_features) for size in {*sizes, batch}}
                          if compile else None)
        self._prefill_compiled = (
            {rows: _compile(self._prefill) for rows in PREFILL_ROWS} if compile else None
        )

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

    def move_row(self, source, row):
        for keys, values in zip(self.cache.key_cache, self.cache.value_cache):
            keys[row] = keys[source]
            values[row] = values[source]

    def _hidden(self, ids, positions, cache, visible):
        decoder = self.model.model
        hidden = decoder.embed_tokens(ids)
        rope = decoder.rotary_emb(hidden, positions)
        mask = visible[:, None]
        if self.model.config._attn_implementation == "eager":
            mask = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill_(
                ~mask, torch.finfo(hidden.dtype).min)
        cache_arg = {self._cache_keyword: cache}
        features = {}
        for i, layer in enumerate(decoder.layers):
            hidden = layer(hidden, attention_mask=mask, position_ids=positions,
                           cache_position=positions, position_embeddings=rope,
                           use_cache=True, **cache_arg)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            if i in self.target_layer_ids:
                features[i] = hidden
        hidden = decoder.norm(hidden)
        last = len(decoder.layers) - 1
        if last in self.target_layer_ids:
            features[last] = hidden
        return hidden, torch.cat([features[i] for i in self.target_layer_ids], dim=-1)

    def _with_features(self, ids, positions, width=None):
        visible = self._slots[:width] <= positions[:, :, None]
        cache = self.cache if width is None else _PrefixCache(self.cache, width)
        hidden, features = self._hidden(ids, positions, cache, visible)
        return self.model.lm_head(hidden), features

    def _prefill(self, ids, lengths, rows):
        length = ids.shape[1]
        positions = self._slots[:length].expand(ids.shape[0], length)
        visible = positions[:, :, None] >= positions[:, None, :]
        hidden, features = self._hidden(
            ids, positions, _PrefillCache(self.cache, rows, length), visible)
        last = hidden[torch.arange(ids.shape[0], device=ids.device), lengths - 1]
        return self.model.lm_head(last), features

    def prefill(self, ids, lengths, rows):
        compiled = self._prefill_compiled
        if (compiled is not None and ids.shape[0] in compiled
                and ids.shape[1] == PREFILL_LENGTH):
            torch.compiler.cudagraph_mark_step_begin()
            logits, features = compiled[ids.shape[0]](ids, lengths, rows)
            return logits.clone(), features.clone()
        return self._prefill(ids, lengths, rows)

    def step(self, ids, positions, *, width=None):
        if self._compiled is None:
            if width is None:
                width = int(positions.max()) + 1
            return self._with_features(ids, positions, width)
        torch.compiler.cudagraph_mark_step_begin()
        logits, features = self._compiled[ids.shape[0]](
            ids, positions, width=_graph_width(width, self.short_width))
        return logits.clone(), features.clone()


class BatchDraft:
    def __init__(self, draft, batch, compile=False, sizes=(), grouped=False, short_width=0, checks=1):
        self.short_width = _short_width(short_width, draft.max_len, compile)
        self.draft = draft
        self.grouped = grouped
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
        if compile and short_width:
            # Each check size can request IDs or diagnostic logits at either width.
            graphs = len({*sizes, batch}) * checks * 2 * 2
            config = torch._dynamo.config
            config.cache_size_limit = max(config.cache_size_limit, graphs + 2)
        self._compiled = ({size: _compile(self._propose) for size in {*sizes, batch}}
                          if compile else None)
        self._prefill_compiled = (
            {rows: _compile(self._prefill) for rows in PREFILL_ROWS} if compile else None
        )

    def load_row(self, row):
        for keys, values, layer in zip(self.keys, self.values, self.draft.layers):
            keys[row] = layer.self_attn.keys[0]
            values[row] = layer.self_attn.values[0]

    def move_row(self, source, row):
        for keys, values in zip(self.keys, self.values):
            keys[row] = keys[source]
            values[row] = values[source]

    def _rope(self, positions):
        draft = self.draft
        return draft._cos[0, 0][positions][:, None], draft._sin[0, 0][positions][:, None]

    def _heads(self, projected, head_dim):
        return projected.view(projected.shape[0], projected.shape[1], -1, head_dim).transpose(1, 2)

    def _cache_context(self, attn, context, positions, rope, keys, values):
        rotated = _rotate(attn.k_norm(self._heads(attn.k_proj(context), attn.head_dim)), rope)
        _write(keys, positions, rotated)
        _write(values, positions, self._heads(attn.v_proj(context), attn.head_dim))

    def _attend(self, attn, x, rope, visible, keys, values):
        q = _rotate(attn.q_norm(self._heads(attn.q_proj(x), attn.head_dim)), rope)
        k = _rotate(attn.k_norm(self._heads(attn.k_proj(x), attn.head_dim)), rope)
        v = self._heads(attn.v_proj(x), attn.head_dim)
        keys, values = torch.cat((keys, k), dim=2), torch.cat((values, v), dim=2)
        if self.grouped:
            attended = grouped_attention(q, keys, values, visible, attn.head_dim ** -0.5)
        else:
            attended = F.scaled_dot_product_attention(
                q, repeat_kv(keys, attn.groups), repeat_kv(values, attn.groups), attn_mask=visible)
        return attn.o_proj(attended.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))

    def _propose(self, seeds, features, lengths, counts, width=None, *, return_logits=True):
        draft = self.draft
        rows = seeds.shape[0]
        k = features.shape[1] - 1
        starts = lengths + counts
        context_positions = lengths[:, None] + draft._context_offsets[:k + 1]
        block_positions = starts[:, None] + draft._offsets
        ids = torch.cat((seeds[:, None], draft._masks.expand(rows, -1)), dim=1)
        hidden = draft.embed_tokens(ids)
        context = draft.hidden_norm(draft.fc(features))
        context_rope = self._rope(context_positions)
        block_rope = self._rope(block_positions)
        visible = torch.cat((
            self._slots[:width] < starts[:, None],
            draft._visible_block.expand(rows, BLOCK_SIZE),
        ), dim=1)[:, None, None]
        for i, layer in enumerate(draft.layers):
            attn = layer.self_attn
            keys, values = self.keys[i], self.values[i]
            # Writes use full storage. Only the committed prefix is sliced for attention.
            self._cache_context(attn, context, context_positions, context_rope, keys, values)
            hidden = hidden + self._attend(
                attn, layer.input_layernorm(hidden), block_rope, visible, keys[:rows, :, :width], values[:rows, :, :width],
            )
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        # The layers keep the full block, so the first k proposals do not depend on k.
        base_logits = draft.lm_head(draft.norm(hidden[:, :k]))
        previous = seeds
        tokens, corrected = [], []
        for base in base_logits.unbind(1):
            logits = base + draft.markov_head.markov_w2(draft.markov_head.markov_w1(previous))
            previous = logits.argmax(-1)
            tokens.append(previous)
            if return_logits:
                corrected.append(logits)
        ids = torch.stack(tokens, 1)
        return (ids, torch.stack(corrected, 1)) if return_logits else ids

    def propose(self, seeds, features, lengths, counts, *, width=None, return_logits=True):
        if self._compiled is None:
            if width is None:
                width = int((lengths + counts).max())
            return self._propose(seeds, features, lengths, counts, width, return_logits=return_logits)
        torch.compiler.cudagraph_mark_step_begin()
        output = self._compiled[seeds.shape[0]](
            seeds, features, lengths, counts, width=_graph_width(width, self.short_width),
            return_logits=return_logits)
        if not return_logits:
            return output.clone()
        tokens, logits = output
        return tokens.clone(), logits.clone()

    def _prefill(self, features, rows):
        draft = self.draft
        length = features.shape[1]
        positions = draft._positions[:length].expand(features.shape[0], length)
        rope = self._rope(positions)
        context = draft.hidden_norm(draft.fc(features))
        for i, layer in enumerate(draft.layers):
            attn = layer.self_attn
            keys = _rotate(attn.k_norm(self._heads(attn.k_proj(context), attn.head_dim)), rope)
            values = self._heads(attn.v_proj(context), attn.head_dim)
            self.keys[i][rows, :, :length] = keys.to(dtype=self.keys[i].dtype)
            self.values[i][rows, :, :length] = values.to(dtype=self.values[i].dtype)
        return features

    def prefill(self, features, rows):
        compiled = self._prefill_compiled
        if (compiled is not None and features.shape[0] in compiled
                and features.shape[1] == PREFILL_LENGTH):
            torch.compiler.cudagraph_mark_step_begin()
            self._prefill_compiled[features.shape[0]](features, rows)
            return
        self._prefill(features, rows)


def _cut(tokens, room, eos_ids):
    tokens = tokens[:room]
    for i, token in enumerate(tokens):
        if token in eos_ids:
            return tokens[:i + 1], True
    return tokens, len(tokens) >= room


def _check_arrivals(arrivals, n):
    try:
        values = list(arrivals)
    except TypeError as error:
        raise ValueError("arrivals must be a sequence of times") from error
    if len(values) != n:
        raise ValueError("arrivals must have one time per prompt")
    checked = []
    previous = None
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("arrivals must be nonnegative and not decreasing")
        stamp = float(value)
        if not isfinite(stamp) or stamp < 0 or (previous is not None and stamp < previous):
            raise ValueError("arrivals must be nonnegative and not decreasing")
        checked.append(stamp)
        previous = stamp
    return checked


@torch.inference_mode()
def generate_batch(target, single_target, prompts, max_new, eos_ids, draft=None, single_draft=None,
                   arrivals=None, batch_prefill=False, sizes=None, k=BLOCK_SIZE,
                   prefill_rows=4, refill_at=1):
    if (draft is None) != (single_draft is None):
        raise ValueError("draft and single_draft must both be given or both omitted")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= BLOCK_SIZE:
        raise ValueError(f"k must be an int between 1 and {BLOCK_SIZE}")
    if max_new < 0:
        raise ValueError("max_new must be nonnegative")
    if type(prefill_rows) is not int or prefill_rows not in PREFILL_ROWS:
        raise ValueError(f"prefill_rows must be one of {PREFILL_ROWS}")
    batch, device = target.batch, target.device
    if batch < 1:
        raise ValueError("batch must have at least one slot")
    if type(refill_at) is not int or not 1 <= refill_at <= batch:
        raise ValueError(f"refill_at must be an int from 1 to {batch}")
    if (prefill_rows, refill_at) != (4, 1):
        if not batch_prefill:
            raise ValueError("prefill_rows and refill_at need batch_prefill")
        if arrivals is not None or sizes is not None:
            raise ValueError("prefill_rows and refill_at cannot be used with arrivals or sizes")
    if arrivals is not None:
        arrivals = _check_arrivals(arrivals, len(prompts))
    eos_ids = set(eos_ids)
    # Both caches receive padded verification blocks. The smaller one bounds the run.
    capacity = min(target.max_len, draft.draft.max_len) if draft is not None else target.max_len
    for prompt in prompts:
        if not prompt:
            raise ValueError("prompt_ids must be a nonempty token sequence")
        if len(prompt) + max_new + VERIFY_BLOCK_SIZE > capacity:
            raise ValueError("prompt and generation exceed max_len")
    if sizes is not None:
        sizes = sorted(set(sizes))
        if not sizes or sizes[0] < 1 or sizes[-1] != batch:
            raise ValueError(f"sizes must be positive and end with the batch of {batch}")
    stats = dict(total_seconds=0.0, prefill_seconds=0.0, decode_seconds=0.0,
                 rounds=0, row_rounds=0, drafted=0, accepted=0, prompts=[])
    if target.short_width:
        stats["short_target_rounds"] = 0
    if draft is not None and draft.short_width:
        stats["short_draft_rounds"] = 0
    if sizes is not None:
        stats.update(slot_rounds=0, moves=0)
    if batch_prefill:
        stats.update(prefill_groups=0, prefill_rows=prefill_rows, refill_at=refill_at)
    outputs = [None] * len(prompts)
    finish = [None] * len(prompts)
    track = arrivals is not None
    started = [None] * len(prompts)
    first_token = [None] * len(prompts)
    max_gap = [0.0] * len(prompts)
    last_token = [None] * len(prompts)
    if track:
        stats["idle_seconds"] = 0.0
    if not prompts or max_new == 0:
        stats["prompts"] = [dict(finish_seconds=0.0, tokens=0) for _ in prompts]
        return [[] for _ in prompts], stats

    spec = draft is not None
    feat_width = single_target.model.config.hidden_size * len(single_target.target_layer_ids)
    offsets = torch.arange(k + 1, device=device)
    if spec:
        # The last checked features of every row. Only the first `counts` of a row are used.
        features = torch.zeros(batch, k + 1, feat_width, device=device,
                               dtype=single_target.model.dtype)
    queue = list(range(len(prompts)))
    slots = [None] * batch
    start = _clock(device)

    def elapsed():
        return _clock(device) - start

    def ready():
        if not queue:
            return False
        if not track:
            return True
        return elapsed() >= arrivals[queue[0]]

    def wait_for_arrival():
        while queue and not any(slot is not None for slot in slots):
            wait = arrivals[queue[0]] - elapsed()
            if wait <= 0:
                return
            t0 = perf_counter()
            sleep(wait)
            stats["idle_seconds"] += perf_counter() - t0

    def refill(row):
        while ready():
            index = queue.pop(0)
            prompt = torch.tensor(prompts[index], device=device, dtype=torch.long)
            t0 = _clock(device)
            if track:
                started[index] = t0 - start
            single_target.crop(0)
            logits, prompt_features = single_target.prefill_with_features(prompt)
            if spec:
                single_draft.prefill(prompt_features)
            target.load_row(row, single_target.cache, single_target.length)
            if spec:
                draft.load_row(row)
            stats["prefill_seconds"] += _clock(device) - t0
            token = int(logits.argmax())
            if track:
                first_token[index] = last_token[index] = elapsed()
            done = token in eos_ids or max_new == 1
            state = dict(
                index=index, tokens=[token], pending=token, length=len(prompt),
                draft_length=len(prompt), counts=0,
            )
            if done:
                outputs[index] = state["tokens"]
                finish[index] = _clock(device) - start
                # With arrivals, spend at most one prefill per free slot before decoding.
                if track:
                    return
                continue
            slots[row] = state
            return
        slots[row] = None

    def fill_groups():
        # Padded slots may hold garbage: existing masks hide slots at or after a
        # row's length, and later writes replace them.
        while True:
            free = [row for row, slot in enumerate(slots) if slot is None]
            chosen = []
            while free and ready():
                chosen.append((free.pop(0), queue.pop(0)))
            if not chosen:
                return
            for offset in range(0, len(chosen), prefill_rows):
                group = chosen[offset:offset + prefill_rows]
                lengths = [len(prompts[index]) for _, index in group]
                longest = max(lengths)
                compiled = longest <= PREFILL_LENGTH <= capacity
                width = PREFILL_LENGTH if compiled else longest
                rows_n = len(group)
                if compiled and target._prefill_compiled is not None:
                    rows_n = next(rows for rows in PREFILL_ROWS if rows >= rows_n)
                # Spare rows repeat the first one.
                padded = group + group[:1] * (rows_n - len(group))
                ids = torch.tensor([list(prompts[index]) + [0] * (width - len(prompts[index]))
                                    for _, index in padded], device=device, dtype=torch.long)
                length_t = torch.tensor([len(prompts[index]) for _, index in padded],
                                        device=device, dtype=torch.long)
                row_t = torch.tensor([row for row, _ in padded], device=device, dtype=torch.long)
                t0 = _clock(device)
                if track:
                    stamp = t0 - start
                    for _, index in group:
                        started[index] = stamp
                logits, prompt_features = target.prefill(ids, length_t, row_t)
                if spec:
                    draft.prefill(prompt_features, row_t)
                stats["prefill_seconds"] += _clock(device) - t0
                stats["prefill_groups"] += 1
                tokens = logits.argmax(-1).tolist()
                now = elapsed() if track else None
                for i, (row, index) in enumerate(group):
                    token = tokens[i]
                    if track:
                        first_token[index] = last_token[index] = now
                    done = token in eos_ids or max_new == 1
                    state = dict(
                        index=index, tokens=[token], pending=token, length=lengths[i],
                        draft_length=lengths[i], counts=0,
                    )
                    if done:
                        outputs[index] = state["tokens"]
                        finish[index] = _clock(device) - start
                        continue
                    slots[row] = state
            if track:
                # Reusing a slot freed by immediate EOS can drain an entire burst.
                return

    first_fill = True

    def fill_free():
        nonlocal first_fill
        if batch_prefill:
            free = sum(slot is None for slot in slots)
            # The first fill is never delayed. Later, wait until enough slots are free.
            if (not first_fill and queue and any(slot is not None for slot in slots)
                    and free < min(refill_at, len(queue))):
                return
            first_fill = False
            fill_groups()
            return
        for row in range(batch):
            if slots[row] is None:
                refill(row)

    def pack():
        # Run the smallest size that holds every active request.
        active = sum(slot is not None for slot in slots)
        size = next(size for size in sizes if size >= active)
        for source in range(size, batch):
            if slots[source] is None:
                continue
            row = slots.index(None)
            target.move_row(source, row)
            if spec:
                draft.move_row(source, row)
                features[row] = features[source]
            slots[row], slots[source] = slots[source], None
            stats["moves"] += 1
        stats["slot_rounds"] += size
        return size

    if track:
        wait_for_arrival()
    fill_free()

    while any(slot is not None for slot in slots) or ((track or batch_prefill) and queue):
        if not any(slot is not None for slot in slots):
            if track:
                wait_for_arrival()
            fill_free()
            continue
        size = batch if sizes is None else pack()
        stats["rounds"] += 1
        stats["row_rounds"] += sum(slot is not None for slot in slots)
        # One transfer per round for all rows. Empty rows are zero, and nothing reads their output.
        # One tensor row per field keeps each field contiguous, which the compiled graphs expect.
        seeds, lengths, draft_lengths, counts = torch.tensor([
            [0 if slot is None else slot[field] for slot in slots[:size]]
            for field in ("pending", "length", "draft_length", "counts")
        ], device=device, dtype=torch.long).unbind(0)

        # The scheduler knows these lengths on CPU. Choose a graph without a device sync.
        width = None
        if (target._compiled is None or target.short_width
                or (spec and (draft._compiled is None or draft.short_width))):
            width = max(slot["length"] for slot in slots if slot is not None)
        target_width = None if width is None else width + (k + 1 if spec else 1)
        if target.short_width and target_width <= target.short_width:
            stats["short_target_rounds"] += 1
        if spec:
            if draft.short_width and width <= draft.short_width:
                stats["short_draft_rounds"] += 1
            context = features[:size].masked_fill(offsets[None, :, None] >= counts[:, None, None], 0)
            proposed = draft.propose(seeds, context, draft_lengths, counts, width=width,
                                     return_logits=False)
            ids = torch.cat((seeds[:, None], proposed), 1)
            for row, slot in enumerate(slots):
                if slot is not None:
                    slot["draft_length"] += slot["counts"]
            logits, checked = target.step(ids, lengths[:, None] + offsets, width=target_width)
            features[:size] = checked
            pred = logits.argmax(-1)
            matched = proposed.eq(pred[:, :-1]).to(torch.int64).cumprod(1).sum(1)
            bonus = pred.gather(1, matched[:, None]).squeeze(1)
            packed = torch.cat((proposed, matched[:, None], bonus[:, None]), 1).tolist()
        else:
            logits, _ = target.step(seeds[:, None], lengths[:, None], width=target_width)
            packed = logits[:, 0].argmax(-1).tolist()

        if track:
            now = elapsed()
            for slot in slots:
                if slot is None:
                    continue
                index = slot["index"]
                max_gap[index] = max(max_gap[index], now - last_token[index])
                last_token[index] = now

        finished = []
        for row, slot in enumerate(slots):
            if slot is None:
                continue
            room = max_new - len(slot["tokens"])
            if spec:
                n, bonus = packed[row][k], packed[row][k + 1]
                emitted, done = _cut(packed[row][:n] + [bonus], room, eos_ids)
                stats["drafted"] += k
                stats["accepted"] += min(n, len(emitted))
                slot["counts"] = len(emitted)
            else:
                emitted, done = _cut([packed[row]], room, eos_ids)
            slot["tokens"].extend(emitted)
            slot["pending"] = slot["tokens"][-1]
            slot["length"] += len(emitted)
            if done:
                outputs[slot["index"]] = slot["tokens"]
                finish[slot["index"]] = _clock(device) - start
                finished.append(row)
        if track or batch_prefill:
            for row in finished:
                slots[row] = None
            fill_free()
        else:
            for row in finished:
                refill(row)

    stats["total_seconds"] = _clock(device) - start
    idle = stats["idle_seconds"] if track else 0.0
    stats["decode_seconds"] = stats["total_seconds"] - stats["prefill_seconds"] - idle
    if track:
        stats["prompts"] = [
            dict(finish_seconds=finish[i], tokens=len(outputs[i]),
                 arrival_seconds=arrivals[i], start_seconds=started[i],
                 first_token_seconds=first_token[i], max_gap_seconds=max_gap[i])
            for i in range(len(prompts))
        ]
    else:
        stats["prompts"] = [dict(finish_seconds=finish[i], tokens=len(outputs[i]))
                            for i in range(len(prompts))]
    return outputs, stats
