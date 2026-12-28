import json
import random
import sys
from pathlib import Path

import pytest
import torch

import modal_lookup
import report_copy
import report_lookup
from dflash import DFlashTarget
from dspark import VERIFY_BLOCK_SIZE, DSparkDraft
from lookup import COPY_BLOCK, MIN_MATCH, CopyIndex, generate_copy, generate_lookup
from specdec import HFModel, StaticHFModel, generate_plain
from parity_dspark import tiny_models


def test_copy_index_matches_find_copy_step_by_step():
    rng = random.Random(0)
    checked = 0
    for _ in range(2500):
        tokens = []
        index = CopyIndex([])
        for _step in range(rng.randint(0, 36)):
            tokens.append(rng.randrange(5))
            index.extend(tokens[-1:])
            for limit in (0, 1, 7, 16, 32):
                assert index.find(limit) == report_copy.find_copy(tokens, MIN_MATCH, limit)
                checked += 1
    built = [rng.randrange(4) for _ in range(20)]
    index = CopyIndex(built)
    for limit in (1, 16, 32):
        assert index.find(limit) == report_copy.find_copy(built, MIN_MATCH, limit)
        checked += 1
    assert checked > 3000


@pytest.mark.parametrize("min_match", [1, 2])
def test_copy_index_min_match_matches_brute_force(min_match):
    rng = random.Random(min_match)
    checked = 0
    for _ in range(400):
        tokens = []
        index = CopyIndex([], min_match)
        for _step in range(rng.randint(0, 28)):
            tokens.append(rng.randrange(4))
            index.extend(tokens[-1:])
            for limit in (0, 1, 8, 32):
                assert index.find(limit) == report_copy.find_copy(tokens, min_match, limit)
                checked += 1
    assert checked > 1000


def _tiny_qwen3():
    model, _config = tiny_models()
    return model


def _tiny_qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(44)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
    )).float().eval()


def _wrap(model, kind, max_len):
    if kind == "hf":
        return HFModel(model)
    return StaticHFModel(model, max_len)


def _plain_ids(model, prompt, max_new, eos=()):
    gen = torch.Generator().manual_seed(3)
    return generate_plain(HFModel(model), prompt, max_new, 0, gen, eos)[0]


@pytest.mark.parametrize("family", ["qwen3", "qwen2"])
@pytest.mark.parametrize("kind", ["hf", "static"])
@pytest.mark.parametrize("max_new", [0, 1, 2])
def test_generate_copy_short_limits(family, kind, max_new):
    model = _tiny_qwen3() if family == "qwen3" else _tiny_qwen2()
    prompt = [1, 2, 3, 4, 5, 1, 2, 3, 4]
    target = _wrap(model, kind, 128)
    expected = _plain_ids(model, prompt, max_new)
    actual, stats = generate_copy(target, prompt, max_new, ())
    assert actual == expected
    if max_new == 0:
        assert stats["rounds"] == 0


@pytest.mark.parametrize("family", ["qwen3", "qwen2"])
@pytest.mark.parametrize("kind", ["hf", "static"])
def test_generate_copy_early_eos_and_repeats(family, kind):
    model = _tiny_qwen3() if family == "qwen3" else _tiny_qwen2()
    prompt = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3]
    max_new = 24
    full = _plain_ids(model, prompt, max_new)
    eos = (full[min(3, len(full) - 1)],)
    expected = _plain_ids(model, prompt, max_new, eos)
    target = _wrap(model, kind, 128)
    actual, stats = generate_copy(target, prompt, max_new, eos, min_match=1)
    assert actual == expected
    assert actual[-1] == eos[0]
    copied, copy_stats = generate_copy(_wrap(model, kind, 128), prompt, max_new, (), min_match=1)
    assert copied == full
    assert copy_stats["copy_rounds"] > 0


@pytest.mark.parametrize("family", ["qwen3", "qwen2"])
def test_generate_copy_small_cache_matches_plain(family):
    model = _tiny_qwen3() if family == "qwen3" else _tiny_qwen2()
    prompt = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2]
    max_new = 8
    max_len = len(prompt) + max_new
    assert max_len < len(prompt) + COPY_BLOCK
    expected = _plain_ids(model, prompt, max_new)
    actual, stats = generate_copy(StaticHFModel(model, max_len), prompt, max_new, (), min_match=1)
    assert actual == expected
    assert stats["copy_rounds"] == 0


def _models(max_len):
    model, config = tiny_models()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        draft = DSparkDraft(config, model, max_len=max_len).eval()
    target = DFlashTarget(model, config.target_layer_ids, max_len, block_size=VERIFY_BLOCK_SIZE)
    return model, draft, target


def _plain(model, prompt, max_new, eos=()):
    gen = torch.Generator().manual_seed(3)
    return generate_plain(HFModel(model), prompt, max_new, 0, gen, eos)[0]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("max_new", [1, 2, 8, 40])
@pytest.mark.parametrize("prompt", [
    [1, 2, 3, 4, 5, 1, 2, 3, 4],
    [3, 7, 11, 9, 4, 8, 12],
])
def test_lookup_matches_plain(max_new, prompt):
    model, draft, target = _models(128)
    gen = torch.Generator().manual_seed(3)
    expected = _plain(model, prompt, max_new)
    actual, stats = generate_lookup(target, draft, prompt, max_new, 7, 0, gen, ())
    assert actual == expected
    assert stats["rounds"] >= 0
    if max_new == 1:
        assert stats["rounds"] == 0


@pytest.mark.parametrize("max_new", [8, 40])
def test_lookup_early_eos(max_new):
    model, draft, target = _models(128)
    prompt = [1, 2, 3, 4, 5, 1, 2, 3, 4]
    full = _plain(model, prompt, max_new)
    eos = (full[min(2, len(full) - 1)],)
    expected = _plain(model, prompt, max_new, eos)
    gen = torch.Generator().manual_seed(3)
    actual, _ = generate_lookup(target, draft, prompt, max_new, 7, 0, gen, eos)
    assert actual == expected
    assert actual[-1] == eos[0]


def test_lookup_small_cache_falls_back_and_matches_plain():
    prompt = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2]
    max_new = 20
    max_len = len(prompt) + max_new + VERIFY_BLOCK_SIZE
    assert max_len < len(prompt) + COPY_BLOCK
    model, draft, target = _models(max_len)
    gen = torch.Generator().manual_seed(3)
    expected = _plain(model, prompt, max_new)
    actual, stats = generate_lookup(target, draft, prompt, max_new, 7, 0, gen, ())
    assert actual == expected
    assert stats["copy_rounds"] == 0


def test_lookup_raises_on_nonzero_temperature():
    model, draft, target = _models(64)
    gen = torch.Generator().manual_seed(3)
    with pytest.raises(ValueError, match="temperature 0"):
        generate_lookup(target, draft, [1, 2, 3, 4], 4, 7, 0.5, gen, ())


def _assert_draft_equal(left, right):
    assert left.length == right.length
    for a, b in zip(left.layers, right.layers):
        torch.testing.assert_close(a.self_attn.keys[:, :, :left.length],
                                   b.self_attn.keys[:, :, :right.length])
        torch.testing.assert_close(a.self_attn.values[:, :, :left.length],
                                   b.self_attn.values[:, :, :right.length])


@torch.inference_mode()
def test_append_then_propose_matches_one_by_one_propose():
    model, config = tiny_models()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        appended = DSparkDraft(config, model, max_len=64).eval()
        torch.manual_seed(71)
        sequential = DSparkDraft(config, model, max_len=64).eval()
    width = config.hidden_size * len(config.target_layer_ids)
    rng = torch.Generator().manual_seed(9)
    prompt = torch.randn(10, width, generator=rng)
    extra = torch.randn(11, width, generator=rng)
    tail = extra[-appended.context_size:]
    head = extra[:-appended.context_size]
    seed = torch.tensor([3])
    appended.prefill(prompt)
    sequential.prefill(prompt)
    appended.append(head)
    appended.propose(seed, tail)
    for row in extra:
        sequential.propose(seed, row[None])
    _assert_draft_equal(appended, sequential)
    assert appended.length == 10 + 11


@torch.inference_mode()
def test_lookup_copy_then_dspark_catch_up_and_draft_state(monkeypatch):
    prompt = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]
    max_new = 24
    model, draft, target = _models(128)
    finds = {"n": 0}
    real_find = CopyIndex.find

    def find(self, limit):
        finds["n"] += 1
        if finds["n"] <= 10 and limit > 0:
            # Wrong tokens so each copy round emits one bonus token and unread grows past 8.
            return [31] * min(limit, 4)
        return []

    monkeypatch.setattr(CopyIndex, "find", find)
    events = []
    orig_append = draft.append
    orig_sample = draft.sample
    draft.append = lambda features: (events.append(("append", features.shape[0])), orig_append(features))[1]
    draft.sample = lambda seed, features, count, temperature, gen: (
        events.append(("sample", features.shape[0])),
        orig_sample(seed, features, count, temperature, gen),
    )[1]

    gen = torch.Generator().manual_seed(3)
    expected = _plain(model, prompt, max_new)
    rounds = []
    actual, stats = generate_lookup(
        target, draft, prompt, max_new, 7, 0, gen, (), accepted_per_round=rounds,
    )
    assert actual == expected
    assert stats["copy_rounds"] >= 10

    unread_before_dspark = []
    pending_append = 0
    for kind, size in events:
        if kind == "append":
            pending_append = size
        else:
            unread_before_dspark.append(size + pending_append)
            pending_append = 0
    assert any(count > 8 for count in unread_before_dspark)

    # Replay committed features one-by-one and require the lookup draft to match
    # after the same number of consumed rows.
    target.crop(0)
    ids = torch.tensor(prompt + actual, dtype=torch.long)
    _, features = target.prefill_with_features(ids)
    _, config = tiny_models()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        reference = DSparkDraft(config, model, max_len=128).eval()
    reference.prefill(features[:len(prompt)])
    consumed = draft.length - len(prompt)
    seed = torch.tensor([actual[0]])
    for row in features[len(prompt):len(prompt) + consumed]:
        reference.propose(seed, row[None])
    _assert_draft_equal(draft, reference)
    assert consumed > 0


def test_report_lookup_hand_numbers(tmp_path):
    folder = tmp_path / "lookup-hand"
    folder.mkdir()
    prompts = [
        dict(id="a", kind="edit", prompt_ids=[1, 2, 3]),
        dict(id="b", kind="edit", prompt_ids=[4, 5, 6]),
    ]

    def stats(seconds, prefill, rounds, copy_rounds=0, copy_accepted=0):
        return dict(seconds=seconds, prefill_seconds=prefill, rounds=rounds,
                    drafted=rounds, accepted=rounds, copy_rounds=copy_rounds,
                    copy_drafted=copy_rounds, copy_accepted=copy_accepted)

    def run(kind, outputs, rows):
        return dict(kind=kind, outputs=outputs, stats=rows, accepted_per_round=None)

    payload = dict(
        set="edits",
        gpu_name="test",
        precision="bf16",
        config=dict(k=7),
        prompts=prompts,
        peak_memory_bytes=1,
        compare=dict(
            dspark=dict(n_differ=0, max_gap=None),
            copy=dict(n_differ=1, max_gap=0.25),
            dspark_runs_identical=True,
            copy_runs_identical=True,
        ),
        runs=[
            run("dspark", [[1, 2, 3, 4], [5, 6]],
                [stats(0.4, 0.1, 2), stats(0.2, 0.1, 1)]),
            run("copy", [[1, 2, 3, 4], [5, 6]],
                [stats(0.2, 0.1, 1, 1, 3), stats(0.2, 0.1, 1, 0, 0)]),
            run("copy", [[1, 2, 3, 4], [5, 6]],
                [stats(0.2, 0.1, 1, 1, 3), stats(0.2, 0.1, 1, 0, 0)]),
            run("dspark", [[1, 2, 3, 4], [5, 6]],
                [stats(0.4, 0.1, 2), stats(0.2, 0.1, 1)]),
            run("plain", [[1, 2, 3, 4], [5, 6]],
                [stats(0.8, 0.1, 4), stats(0.4, 0.1, 2)]),
        ],
    )
    (folder / "edits.json").write_text(json.dumps(payload))
    summary = report_lookup.summarize(folder)
    json.dumps(summary)
    edits = summary["sets"]["edits"]
    # tokens 6; dspark decode seconds 0.6 mean; copy 0.4; plain 1.2
    assert edits["kinds"]["plain"]["decode_tok_s"] == pytest.approx(6 / 1.2)
    assert edits["kinds"]["dspark"]["decode_tok_s"] == pytest.approx(6 / 0.6)
    assert edits["kinds"]["copy"]["decode_tok_s"] == pytest.approx(6 / 0.4)
    assert edits["kinds"]["plain"]["whole_tok_s"] == pytest.approx(6 / 1.4)
    assert edits["kinds"]["copy"]["copy_round_share"] == pytest.approx(0.5)
    assert edits["kinds"]["copy"]["accepted_per_copy_round"] == pytest.approx(3.0)
    assert edits["kinds"]["dspark"]["tokens_per_round"] == pytest.approx(6 / 3)
    assert edits["speedups"]["dspark_over_plain"] == pytest.approx(1.2 / 0.6)
    assert edits["speedups"]["copy_over_plain"] == pytest.approx(1.2 / 0.4)
    assert edits["speedups"]["copy_over_dspark"] == pytest.approx(0.6 / 0.4)
    # prompt a: 0.4/0.2=2; prompt b: 0.2/0.2=1; none slower
    assert edits["speedups"]["copy_over_dspark_median"] == pytest.approx(1.5)
    assert edits["speedups"]["copy_over_dspark_min"] == pytest.approx(1.0)
    assert edits["speedups"]["copy_over_dspark_max"] == pytest.approx(2.0)
    assert edits["speedups"]["prompts_slower"] == 0
    assert edits["n_differ"]["copy"] == 1
    assert edits["largest_gap"] == pytest.approx(0.25)
    assert Path(report_lookup.RESULTS).name == "results"


def test_modal_lookup_rejects_bad_gpu_before_remote(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("remote call")

    monkeypatch.setattr(modal_lookup.prepare_edits, "remote", boom)
    monkeypatch.setattr(modal_lookup.prepare_prompts48, "remote", boom)
    monkeypatch.setattr(modal_lookup.run_edits, "spawn", boom)
    monkeypatch.setattr(modal_lookup.run_prompts48, "spawn", boom)
    monkeypatch.setattr(modal_lookup.run_edits_h100, "spawn", boom)
    monkeypatch.setattr(modal_lookup.run_prompts48_h100, "spawn", boom)
    with pytest.raises(ValueError, match="gpu"):
        modal_lookup.main(gpu="T4")
    with pytest.raises(ValueError, match="gpu"):
        modal_lookup.main(gpu="A100")
    modal_lookup._validate_args("both", 50, "L4")
    modal_lookup._validate_args("edits", 1, "H100")


def test_report_lookup_out_and_gpu(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "lookup-out"
    folder.mkdir()
    stats = dict(seconds=0.2, prefill_seconds=0.1, rounds=1, drafted=1, accepted=1,
                 copy_rounds=0, copy_drafted=0, copy_accepted=0)
    run = lambda kind: dict(kind=kind, outputs=[[1, 2]], stats=[stats], accepted_per_round=None)
    payload = dict(
        set="edits", gpu_name="NVIDIA H100", precision="bf16", config=dict(k=7, gpu="H100"),
        prompts=[dict(id="a", kind="edit", prompt_ids=[1])], peak_memory_bytes=1,
        compare=dict(dspark=dict(n_differ=0, max_gap=None), copy=dict(n_differ=0, max_gap=None),
                     dspark_runs_identical=True, copy_runs_identical=True),
        runs=[run("dspark"), run("copy"), run("copy"), run("dspark"), run("plain")],
    )
    (folder / "edits.json").write_text(json.dumps(payload))
    output = tmp_path / "results"
    monkeypatch.setattr(report_lookup, "RESULTS", output)

    monkeypatch.setattr(sys, "argv", ["report_lookup.py", str(folder)])
    report_lookup.main()
    assert (output / "lookup_summary.json").is_file()
    assert "NVIDIA H100" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["report_lookup.py", str(folder), "--out", "lookup_h100.json"])
    report_lookup.main()
    assert (output / "lookup_h100.json").is_file()

    monkeypatch.setattr(sys, "argv", ["report_lookup.py", str(folder), "--out", "nested/name.json"])
    with pytest.raises(SystemExit):
        report_lookup.main()
