"""Deterministic arrival traces. Each prefill or decode step costs one clock tick."""
from types import SimpleNamespace

import pytest
import torch

import batch


class Server:
    device = torch.device("cpu")
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=1), dtype=torch.float32)
    target_layer_ids = (0,)
    cache = None
    length = 1
    max_len = 128
    short_width = 0
    _compiled = _prefill_compiled = None

    def __init__(self, slots=2):
        self.batch = slots
        self.now = 0

    def advance(self, ticks):
        self.now += ticks

    def crop(self, length):
        pass

    def load_row(self, row, cache, length):
        pass

    def move_row(self, source, row):
        pass

    def prefill_with_features(self, ids):
        self.advance(1)
        return torch.nn.functional.one_hot(ids[0], 3), None

    def prefill(self, ids, lengths, rows):
        self.advance(1)
        return torch.nn.functional.one_hot(ids[:, 0], 3), None

    def step(self, ids, positions, *, width):
        self.advance(1)
        # 0 ends at prefill, 2 ends on the first decode step, 1 keeps decoding.
        return torch.nn.functional.one_hot(ids % 2, 3), None


def simulate(monkeypatch, tokens, arrivals, grouped, *, slots=2, limit=6, sizes=None):
    server = Server(slots)
    monkeypatch.setattr(batch, "_clock", lambda device: server.now)
    monkeypatch.setattr(batch, "perf_counter", lambda: server.now)
    monkeypatch.setattr(batch, "sleep", server.advance)
    return batch.generate_batch(server, server, [[t] for t in tokens], limit, {0},
                                arrivals=arrivals, batch_prefill=grouped, sizes=sizes)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("start", ["empty_slot", "finished_slot", "initial"])
def test_immediate_eos_burst_cannot_block_active_decode(monkeypatch, grouped, start):
    initial = [1, 2] if start == "finished_slot" else [1]
    arrivals = [0] * len(initial) + [0 if start == "initial" else 1.5] * 64
    outputs, stats = simulate(monkeypatch, initial + [0] * 64, arrivals, grouped)
    assert outputs[0] == [1] * 6
    assert outputs[len(initial):] == [[0]] * 64
    rows = stats["prompts"]
    # With one spare slot, interleave at most one prefill before each decode.
    assert rows[0]["max_gap_seconds"] <= 2
    assert rows[0]["finish_seconds"] < rows[-1]["start_seconds"]


@pytest.mark.parametrize("arrivals", [None, [0]])
def test_zero_slots_rejected_before_admission(monkeypatch, arrivals):
    server = Server(0)
    # Stop an empty scheduler that keeps polling the same ready request.
    ticks = iter(range(10))
    monkeypatch.setattr(batch, "_clock", lambda device: next(ticks))
    with pytest.raises(ValueError, match="batch"):
        batch.generate_batch(server, server, [[1]], 2, {0}, arrivals=arrivals)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("sizes", [None, (1, 2, 4)])
def test_fifo_with_bursts_idle_periods_and_mixed_lengths(monkeypatch, grouped, sizes):
    tokens = [0] * 9 + [1, 2, 0, 1] * 12 + [0, 2, 1]
    arrivals = [0] * 9 + [10 + i // 8 for i in range(48)] + [500, 501, 501]
    outputs, stats = simulate(monkeypatch, tokens, arrivals, grouped, slots=4, sizes=sizes)
    expected = {0: [0], 1: [1] * 6, 2: [2, 0]}
    assert outputs == [expected[t] for t in tokens]
    rows = stats["prompts"]
    assert stats["idle_seconds"] > 0
    starts = [r["start_seconds"] for r in rows]
    assert starts == sorted(starts)
    for arrival, row in zip(arrivals, rows, strict=True):
        assert arrival <= row["start_seconds"] <= row["first_token_seconds"] <= row["finish_seconds"]
        assert row["max_gap_seconds"] <= 4
