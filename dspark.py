import torch
from torch import nn

from dflash import DFlashDraft, _generate
from specdec import _prob


BLOCK_SIZE = 7
VERIFY_BLOCK_SIZE = BLOCK_SIZE + 1


def _set_rope_theta(config):
    # Transformers 4 reads rope_theta, not the Transformers 5 rope_parameters.
    if rope := getattr(config, "rope_parameters", None):
        if rope["rope_type"] != "default":
            raise ValueError("DSpark requires default RoPE")
        config.rope_theta = rope["rope_theta"]


class DSparkDraft(DFlashDraft):
    block_size = BLOCK_SIZE
    context_size = VERIFY_BLOCK_SIZE

    def __init__(self, config, target_model, max_len, *, compile=False, _weights_device=None):
        _set_rope_theta(config)
        super().__init__(config, target_model, max_len, compile=compile, _weights_device=_weights_device)
        if config.markov_head_type != "vanilla" or config.markov_rank <= 0:
            raise ValueError("DSpark requires a vanilla Markov head")
        options = dict(device=_weights_device or self.device, dtype=target_model.dtype)
        vocab, width, rank = config.vocab_size, config.hidden_size, config.markov_rank
        self.embed_tokens = nn.Embedding(vocab, width, padding_idx=config.pad_token_id, **options)
        self.lm_head = nn.Linear(width, vocab, bias=False, **options)
        self.markov_head = nn.Module()
        self.markov_head.markov_w1 = nn.Embedding(vocab, rank, **options)
        self.markov_head.markov_w2 = nn.Linear(rank, vocab, bias=False, **options)
        # Load strictly but do not run confidence: padded target passes cost about the same for 3 to 16 tokens.
        if config.enable_confidence_head:
            confidence_width = width + (rank if config.confidence_head_with_markov else 0)
            self.confidence_head = nn.Module()
            self.confidence_head.proj = nn.Linear(confidence_width, 1, **options)

    def _layout(self, config):
        if config.block_size != BLOCK_SIZE or config.use_sliding_window:
            raise ValueError("DSpark requires a 7-token block and full attention")
        return tuple(config.target_layer_ids), config.mask_token_id

    def _load_checkpoint(self, weights, target_model):
        super()._load_checkpoint(weights, target_model)
        for name, target in zip(("embed_tokens", "lm_head"), self._io):
            source = weights[f"{name}.weight"]
            weight = getattr(self, name).weight
            if source.dtype != weight.dtype:
                weight = source.to(self.device)
            if torch.equal(weight, target.weight):
                setattr(self, name, target)
                print(f"DSpark {name}: shared target weights")
            else:
                print(f"DSpark {name}: kept checkpoint weights")

    def forward(self, seed, features, context_positions, block_positions, noise=None):
        hidden = self._backbone(self.embed_tokens, seed, features, context_positions, block_positions)
        base_logits = self.lm_head(self.norm(hidden))
        previous = seed
        tokens, corrected = [], []
        for i, base in enumerate(base_logits.unbind()):
            logits = base + self.markov_head.markov_w2(self.markov_head.markov_w1(previous))[0]
            scores = logits if noise is None else logits.float() + noise[i]
            previous = scores.argmax().reshape(1)
            tokens.append(previous)
            corrected.append(logits)
        return torch.cat(tokens), torch.stack(corrected)

    def gumbel_noise(self, gen):
        return torch.empty((BLOCK_SIZE, self.lm_head.out_features), device=self.device,
                           dtype=torch.float32).exponential_(generator=gen).log_().neg_()

    def propose(self, seed, features, noise=None):
        return self._run_proposal(seed, features, noise)

    def sample(self, seed, features, count, temperature, gen):
        noise = self.gumbel_noise(gen).mul_(temperature) if temperature > 0 else None
        tokens, logits = self.propose(seed, features, noise)
        drafted = tokens[:count]
        if temperature == 0:
            # Build q from the drafted tokens so tie-breaking cannot differ from a second argmax.
            q = torch.zeros_like(logits[:count], dtype=torch.float32).scatter_(-1, drafted[:, None], 1)
            return drafted, q
        return drafted, _prob(logits[:count], temperature)


def generate_dspark(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids,
                    *, accepted_per_round=None):
    return _generate(target, draft, prompt_ids, max_new, k, temperature, gen, eos_ids,
                     draft.sample, BLOCK_SIZE, accepted_per_round)
