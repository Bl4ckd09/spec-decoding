from time import perf_counter

import torch


def _prob(logits, temperature):
    if temperature == 0:
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(
            -1, logits.argmax(dim=-1, keepdim=True), 1
        )
    return (logits.float() / temperature).softmax(dim=-1)


def accept(p, q, drafted, gen):
    """Return the accepted prefix length and the replacement or bonus token."""
    drafted = torch.as_tensor(drafted, dtype=torch.long, device=p.device)
    k = drafted.numel()
    if k:
        ids = drafted[:, None]
        proposed = q.gather(1, ids).squeeze(1)
        target = p[:k].gather(1, ids).squeeze(1)
        # Multiplying by q avoids division and gives the same rejection test.
        reject = torch.rand(k, device=p.device, generator=gen) * proposed >= target
        # The sentinel is the first true entry when no proposal is rejected.
        n = torch.cat((reject, reject.new_ones(1))).to(torch.int32).argmax().item()
    else:
        n = 0
    weights = (p[n] - q[n]).clamp_min_(0) if n < k else p[k]
    # Multinomial normalizes the nonnegative residual weights.
    return n, torch.multinomial(weights, 1, generator=gen).item()


class HFModel:
    def __init__(self, model):
        from transformers import DynamicCache

        self.model = model.eval()
        self.device = model.device
        self.cache = DynamicCache()

    @property
    def length(self):
        return self.cache.get_seq_length()

    def crop(self, n):
        self.cache.crop(n)

    def _forward(self, new_ids, keep):
        return self.model(
            input_ids=new_ids[None], past_key_values=self.cache,
            use_cache=True, logits_to_keep=keep,
        ).logits[0]

    def forward(self, new_ids):
        return self._forward(new_ids, 0)

    def prefill(self, ids):
        return self._forward(ids, 1)[0]


class StaticHFModel:
    def __init__(self, model, max_len, compiled_lengths=()):
        from transformers import StaticCache

        self.model = model.eval()
        self.device = model.device
        self.length = 0
        self.max_len = max_len
        # The 4.57 constructor accepts the extra 4.51 arguments but ignores them.
        self.cache = StaticCache(config=model.config, max_cache_len=max_len,
                                 max_batch_size=1, device=self.device, dtype=model.dtype)
        if hasattr(self.cache, "early_initialization"):
            config = model.config.get_text_config(decoder=True)
            head_dim = config.head_dim or config.hidden_size // config.num_attention_heads
            self.cache.early_initialization(
                1, config.num_key_value_heads, head_dim, model.dtype, self.device,
            )
        self._positions = torch.arange(max_len, device=self.device)
        self._compiled_lengths = frozenset(compiled_lengths)
        if self._compiled_lengths:
            self._compiled = torch.compile(self._logits, mode="reduce-overhead", fullgraph=True,
                                           dynamic=False)

    def crop(self, n):
        self.length = min(self.length, n)

    def _logits(self, new_ids, positions, keep):
        return self.model(
            input_ids=new_ids[None], past_key_values=self.cache, cache_position=positions,
            use_cache=True, logits_to_keep=keep,
        ).logits[0]

    def _forward(self, new_ids, keep, compiled=False):
        end = self.length + new_ids.numel()
        if end > self.max_len:
            raise ValueError(f"Static cache capacity exceeded: {end} tokens > max_len={self.max_len}")
        positions = self._positions[self.length:end]
        if compiled:
            torch.compiler.cudagraph_mark_step_begin()
            logits = self._compiled(new_ids, positions, keep).clone()
        else:
            logits = self._logits(new_ids, positions, keep)
        self.length = end
        return logits

    def forward(self, new_ids):
        return self._forward(new_ids, 0, new_ids.numel() in self._compiled_lengths)

    def prefill(self, ids):
        return self._forward(ids, 1)[0]


class MarkovModel:
    def __init__(self, logits):
        self.logits = logits
        self.device = logits.device
        self.length = 0

    def crop(self, n):
        self.length = min(self.length, n)

    def forward(self, new_ids):
        self.length += new_ids.numel()
        return self.logits[new_ids]


def _prefill(model, ids):
    model.crop(0)
    if isinstance(model, (HFModel, StaticHFModel)):
        return model.prefill(ids)
    return model.forward(ids)[-1]


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _inputs(target, prompt_ids, max_new, temperature):
    if max_new < 0 or temperature < 0:
        raise ValueError("max_new and temperature must be nonnegative")
    ids = torch.as_tensor(prompt_ids, device=target.device, dtype=torch.long)
    if ids.ndim != 1 or not ids.numel():
        raise ValueError("prompt_ids must be a nonempty token sequence")
    return ids


def _gaps(logits):
    top = logits.topk(2, dim=-1).values.float()
    return (top[..., 0] - top[..., 1]).reshape(-1).tolist()


@torch.inference_mode()
def generate_plain(target, prompt_ids, max_new, temperature, gen, eos_ids, *, logit_gaps=None):
    ids = _inputs(target, prompt_ids, max_new, temperature)
    stats = dict(drafted=0, accepted=0, rounds=0, seconds=0.0, prefill_seconds=0.0)
    if max_new == 0:
        return [], stats
    start = _clock(ids.device)
    logits = _prefill(target, ids)
    decode = _clock(ids.device)
    tokens = []
    for i in range(max_new):
        if i:
            logits = target.forward(sample)[0]
        sample = (logits.argmax().reshape(1) if temperature == 0 else
                  torch.multinomial(_prob(logits, temperature), 1, generator=gen))
        token = sample.item()
        tokens.append(token)
        if logit_gaps is not None:
            logit_gaps.extend(_gaps(logits))
        if token in eos_ids:
            break
    stats.update(rounds=len(tokens), seconds=_clock(ids.device) - decode,
                 prefill_seconds=decode - start)
    return tokens, stats


@torch.inference_mode()
def generate_spec(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids,
                  *, logit_gaps=None):
    ids = _inputs(target, prompt_ids, max_new, temperature)
    if k < 1 or draft.device != ids.device:
        raise ValueError("k must be positive and both models must use the same device")
    stats = dict(drafted=0, accepted=0, rounds=0, seconds=0.0, prefill_seconds=0.0)
    if max_new == 0:
        return [], stats
    start = _clock(ids.device)
    p0, q0 = _prefill(target, ids), _prefill(draft, ids)
    decode = _clock(ids.device)
    # Keep the committed sequence on device for cache catch-up and verification.
    prompt_len = ids.numel()
    context = torch.empty(prompt_len + max_new, device=ids.device, dtype=torch.long)
    context[:prompt_len] = ids
    end = prompt_len
    tokens = []
    while len(tokens) < max_new:
        count = min(k, max_new - len(tokens) - 1)
        first = not tokens
        proposed, probs = [], []
        for i in range(count):
            if first and i == 0:
                logits = q0
            elif i == 0:
                logits = draft.forward(context[draft.length:end])[-1]
            else:
                logits = draft.forward(proposed[-1])[-1]
            q = _prob(logits, temperature)
            sample = (logits.argmax().reshape(1) if temperature == 0 else
                      torch.multinomial(q, 1, generator=gen))
            probs.append(q)
            proposed.append(sample)
        # The target is missing only the pending token after round one.
        if proposed:
            context[end:end + count] = torch.cat(proposed)
        if first:
            logits = (torch.cat((p0[None], target.forward(context[end:end + count])))
                      if count else p0[None])
        else:
            logits = target.forward(context[end - 1:end + count])
        stats["rounds"] += int(not first or count > 0)
        p = _prob(logits, temperature)
        q = torch.stack(probs) if probs else p[:0]
        n, token = accept(p, q, context[end:end + count], gen)
        emitted = context[end:end + n].tolist()
        emitted.append(token)
        for i, value in enumerate(emitted):
            if value in eos_ids:
                emitted = emitted[:i + 1]
                break
        stats["drafted"] += count
        stats["accepted"] += min(n, len(emitted))
        if logit_gaps is not None:
            logit_gaps.extend(_gaps(logits[:len(emitted)]))
        end += len(emitted)
        context[end - 1] = emitted[-1]
        tokens.extend(emitted)
        # Leave the last output pending. On full acceptance the draft is also
        # missing its last proposal. Its next forward ingests both at once.
        target.crop(end - 1)
        draft.crop(min(draft.length, end - 1))
        if emitted[-1] in eos_ids:
            break
    stats.update(seconds=_clock(ids.device) - decode, prefill_seconds=decode - start)
    return tokens, stats
