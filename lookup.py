import torch

from dspark import BLOCK_SIZE
from specdec import _clock, _inputs, _prob, accept


COPY_LIMIT = 32
COPY_BLOCK = 33
MIN_MATCH = 4
MAX_MATCH = 16


class CopyIndex:
    def __init__(self, tokens, min_match=MIN_MATCH):
        self.min_match = min_match
        self.tokens = []
        self._grams = {}
        self.extend(tokens)

    def extend(self, tokens):
        start = len(self.tokens)
        self.tokens.extend(int(token) for token in tokens)
        width = self.min_match
        for end in range(max(start, width - 1), len(self.tokens)):
            gram = tuple(self.tokens[end - width + 1:end + 1])
            self._grams.setdefault(gram, []).append(end - width + 1)

    def find(self, limit):
        tokens = self.tokens
        n = len(tokens)
        width = self.min_match
        if limit <= 0 or n <= width:
            return []
        max_len = min(MAX_MATCH, n - 1)
        gram = tuple(tokens[-width:])
        best_len = 0
        best_end = None
        for start in self._grams.get(gram, ()):
            # The current suffix is indexed too; a match must end before it.
            if start + width >= n:
                continue
            length = width
            while (length < max_len and start - (length - width) > 0
                   and tokens[start - (length - width) - 1] == tokens[n - length - 1]):
                length += 1
            match_start = start - (length - width)
            if match_start < 0 or match_start + length >= n:
                continue
            if length > best_len or (length == best_len and match_start + length >= (best_end or 0)):
                best_len = length
                best_end = match_start + length
        if best_end is None:
            return []
        return list(tokens[best_end:best_end + limit])


def _cut_eos(emitted, eos_ids):
    for i, value in enumerate(emitted):
        if value in eos_ids:
            return emitted[:i + 1]
    return emitted


@torch.inference_mode()
def generate_lookup(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids,
                    *, accepted_per_round=None):
    if temperature != 0:
        raise ValueError("generate_lookup requires temperature 0")
    ids = _inputs(target, prompt_ids, max_new, temperature)
    if not 1 <= k <= BLOCK_SIZE or draft.device != ids.device:
        raise ValueError(f"k must be between 1 and {BLOCK_SIZE} and both models must use the same device")
    stats = dict(drafted=0, accepted=0, rounds=0, seconds=0.0, prefill_seconds=0.0,
                 copy_rounds=0, copy_drafted=0, copy_accepted=0)
    if max_new == 0:
        return [], stats
    start = _clock(ids.device)
    target.crop(0)
    logits, features = target.prefill_with_features(ids)
    draft.prefill(features)
    index = CopyIndex(ids.tolist())
    features = features[:0]
    decode = _clock(ids.device)
    seed = logits.argmax().reshape(1)
    tokens = [seed.item()]
    index.extend(tokens)
    while len(tokens) < max_new and tokens[-1] not in eos_ids:
        remaining = max_new - len(tokens) - 1
        copied = index.find(min(COPY_LIMIT, remaining))
        use_copy = bool(copied) and target.length + COPY_BLOCK <= target.max_len
        if use_copy:
            proposed = seed.new_tensor(copied)
            count = proposed.numel()
            logits, verified = target.verify(torch.cat((seed, proposed)), COPY_BLOCK)
            greedy = logits.argmax(-1).tolist()
            n = 0
            while n < count and copied[n] == greedy[n]:
                n += 1
            token = greedy[n]
        else:
            context = draft.context_size
            if features.shape[0] > context:
                draft.append(features[:-context])
                features = features[-context:]
            count = min(k, remaining)
            if count:
                proposed, q = draft.sample(seed, features, count, temperature, gen)
                block = torch.cat((seed, proposed))
            else:
                block = seed
                proposed = seed[:0]
                q = logits[:0]
            logits, verified = target.verify(block)
            n, token = accept(_prob(logits, temperature), q if count else logits[:0],
                              proposed, gen)
        emitted = _cut_eos(proposed[:n].tolist() + [token], eos_ids)
        accepted = min(n, len(emitted))
        stats["drafted"] += count
        stats["accepted"] += accepted
        stats["rounds"] += 1
        if use_copy:
            stats["copy_rounds"] += 1
            stats["copy_drafted"] += count
            stats["copy_accepted"] += accepted
        if accepted_per_round is not None:
            accepted_per_round.append(accepted)
        tokens.extend(emitted)
        index.extend(emitted)
        target.crop(ids.numel() + len(tokens) - 1)
        kept = verified[:len(emitted)]
        features = torch.cat((features, kept)) if use_copy else kept
        seed = seed.new_tensor([emitted[-1]])
    stats.update(seconds=_clock(ids.device) - decode, prefill_seconds=decode - start)
    return tokens, stats


@torch.inference_mode()
def generate_copy(target, prompt_ids, max_new, eos_ids, *, min_match=MIN_MATCH,
                  accepted_per_round=None):
    ids = _inputs(target, prompt_ids, max_new, 0)
    stats = dict(drafted=0, accepted=0, rounds=0, seconds=0.0, prefill_seconds=0.0,
                 copy_rounds=0, copy_drafted=0, copy_accepted=0)
    if max_new == 0:
        return [], stats
    start = _clock(ids.device)
    target.crop(0)
    logits = target.prefill(ids)
    index = CopyIndex(ids.tolist(), min_match)
    decode = _clock(ids.device)
    seed = logits.argmax().reshape(1)
    tokens = [seed.item()]
    index.extend(tokens)
    max_len = getattr(target, "max_len", None)
    while len(tokens) < max_new and tokens[-1] not in eos_ids:
        remaining = max_new - len(tokens) - 1
        copied = index.find(min(COPY_LIMIT, remaining))
        use_copy = bool(copied) and (max_len is None or target.length + COPY_BLOCK <= max_len)
        if use_copy:
            proposed = seed.new_tensor(copied)
            count = proposed.numel()
            block = torch.cat((seed, proposed))
        else:
            count = 0
            block = seed
        # One host transfer of the greedy ids for this round.
        greedy = target.forward(block).argmax(-1).tolist()
        n = 0
        while n < count and copied[n] == greedy[n]:
            n += 1
        emitted = _cut_eos(copied[:n] + [greedy[n]], eos_ids)
        accepted = min(n, len(emitted))
        stats["drafted"] += count
        stats["accepted"] += accepted
        stats["rounds"] += 1
        if use_copy:
            stats["copy_rounds"] += 1
            stats["copy_drafted"] += count
            stats["copy_accepted"] += accepted
        if accepted_per_round is not None:
            accepted_per_round.append(accepted)
        tokens.extend(emitted)
        index.extend(emitted)
        target.crop(ids.numel() + len(tokens) - 1)
        seed = seed.new_tensor([emitted[-1]])
    stats.update(seconds=_clock(ids.device) - decode, prefill_seconds=decode - start)
    return tokens, stats
