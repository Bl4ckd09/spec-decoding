from time import perf_counter

import torch


def _prob(logits, temperature):
    if temperature == 0:
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(
            -1, logits.argmax(dim=-1, keepdim=True), 1
        )
    return (logits.float() / temperature).softmax(dim=-1)


def _greedy_block(logits, drafted):
    """Compare actual proposals with target argmax IDs using one host transfer."""
    k = drafted.numel()
    ids = torch.cat((drafted, logits.argmax(dim=-1))).tolist()
    n = 0
    while n < k and ids[n] == ids[k + n]:
        n += 1
    # Matching prefix followed by the correction or the all-accepted bonus.
    return n, ids[k:k + n + 1]


def accept(p, q, drafted, gen):
    """Return the accepted prefix length and the replacement or bonus token."""
    drafted = torch.as_tensor(drafted, dtype=torch.long, device=p.device)
    k = drafted.numel()
    if k:
        ids = drafted[:, None]
        # Rounded softmax rows can have slightly different total mass.
        # Normalize the selected entries without expanding both full matrices.
        dtype = torch.float32 if p.device.type == "mps" else torch.float64
        q_mass = q[:k].sum(dim=1, dtype=dtype)
        p_mass = p[:k].sum(dim=1, dtype=dtype)
        proposed = q[:k].gather(1, ids).squeeze(1).to(dtype) / q_mass
        target = p[:k].gather(1, ids).squeeze(1).to(dtype) / p_mass
        # Multiplying by q avoids division and gives the same rejection test.
        reject = torch.rand(k, device=p.device, generator=gen) * proposed >= target
        # The sentinel is the first true entry when no proposal is rejected.
        n = torch.cat((reject, reject.new_ones(1))).to(torch.int32).argmax().item()
    else:
        n = 0
    if n < k:
        # Use the same normalization as the rejection test. Scale before
        # casting so a tiny positive residual cannot round entirely to zero.
        residual = (p[n].to(dtype) / p_mass[n] - q[n].to(dtype) / q_mass[n]).clamp_min_(0)
        peak = residual.amax()
        # An impossible proposal with identical rows has no correction law.
        residual = residual / torch.where(peak == 0, 1., peak)
        weights = torch.where(peak == 0, p[n], residual.to(p.dtype))
    else:
        weights = p[k]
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
            head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
            self.cache.early_initialization(
                1, config.num_key_value_heads, head_dim, model.dtype, self.device,
            )
        self._positions = torch.arange(max_len, device=self.device)
        self._compiled_lengths = tuple(sorted(set(compiled_lengths)))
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

    def _forward(self, new_ids, keep, compiled_length=None):
        n = new_ids.numel()
        end = self.length + n
        cache_end = self.length + compiled_length if compiled_length is not None else end
        if cache_end > self.max_len:
            raise ValueError(f"Static cache capacity exceeded: {cache_end} tokens > max_len={self.max_len}")
        positions = self._positions[self.length:cache_end]
        if compiled_length is not None:
            if n < compiled_length:
                new_ids = torch.nn.functional.pad(new_ids, (0, compiled_length - n))
            torch.compiler.cudagraph_mark_step_begin()
            logits = self._compiled(new_ids, positions, keep)[:n].clone()
        else:
            logits = self._logits(new_ids, positions, keep)
        self.length = end
        return logits

    def forward(self, new_ids):
        n = new_ids.numel()
        length = next((length for length in self._compiled_lengths if length >= n), None)
        return self._forward(new_ids, 0, length)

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
                  *, logit_gaps=None, min_confidence=0.0):
    ids = _inputs(target, prompt_ids, max_new, temperature)
    if k < 1 or draft.device != ids.device:
        raise ValueError("k must be positive and both models must use the same device")
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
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
        budget = min(k, max_new - len(tokens) - 1)
        first = not tokens
        proposed, probs = [], []
        for i in range(budget):
            if first and i == 0:
                logits = q0
            elif i == 0:
                logits = draft.forward(context[draft.length:end])[-1]
            else:
                logits = draft.forward(proposed[-1])[-1]
            q = _prob(logits, temperature) if temperature else None
            # Decide before sampling so an attempted proposal still has distribution q.
            if min_confidence:
                confidence = q if temperature else logits.float().softmax(dim=-1)
                if confidence.max().item() < min_confidence:
                    break
            sample = (logits.argmax().reshape(1) if temperature == 0 else
                      torch.multinomial(q, 1, generator=gen))
            if q is not None:
                probs.append(q)
            proposed.append(sample)
        count = len(proposed)
        # Prefill already supplies the first target logits. Later one token is pending.
        if count:
            context[end:end + count] = torch.cat(proposed)
        if first:
            logits = (torch.cat((p0[None], target.forward(context[end:end + count])))
                      if count else p0[None])
        else:
            logits = target.forward(context[end - 1:end + count])
        stats["rounds"] += int(not first or count > 0)
        drafted = context[end:end + count]
        if temperature == 0:
            n, emitted = _greedy_block(logits, drafted)
        else:
            p = _prob(logits, temperature)
            q = torch.stack(probs) if probs else p[:0]
            n, token = accept(p, q, drafted, gen)
            emitted = drafted[:n].tolist() + [token]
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
        # Leave the last output pending. Catch-up starts at the actual draft
        # length, even after rounds that produced no proposals.
        target.crop(end - 1)
        draft.crop(min(draft.length, end - 1))
        if emitted[-1] in eos_ids:
            break
    stats.update(seconds=_clock(ids.device) - decode, prefill_seconds=decode - start)
    return tokens, stats
