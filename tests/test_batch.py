import pytest
import torch

import batch
from batch import BatchDraft, BatchTarget, generate_batch
from dflash import DFlashTarget
from dspark import BLOCK_SIZE, VERIFY_BLOCK_SIZE, DSparkDraft
from parity_dspark import tiny_models
from probe_batch import project
from specdec import HFModel, generate_plain
import modal_batch


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def models():
    model, config = tiny_models()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        draft = DSparkDraft(config, model, max_len=64).eval()
    return model, config, draft


def _rows():
    return (
        torch.tensor([3, 7, 11, 9, 5, 2, 8, 1, 4, 6, 8, 10, 12, 14, 16]),
        torch.tensor([1, 4, 6, 8, 10, 12, 14, 16, 18, 3, 5, 7, 9, 11, 13, 15, 17, 19, 2]),
    )


def _prefill_row(model, config, draft, seq):
    target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    prefix, block = seq[:-VERIFY_BLOCK_SIZE], seq[-VERIFY_BLOCK_SIZE:]
    _, prefix_features = target.prefill_with_features(prefix)
    logits, features = target.verify(block)
    target.crop(len(prefix))
    draft.prefill(prefix_features)
    return target, prefix, block, logits, features, logits[-1].argmax()


@torch.inference_mode()
@pytest.mark.parametrize("n", [8, 1])
def test_batch_target_matches_single_request(models, n):
    model, config, draft = models
    sequences = _rows()
    batch = BatchTarget(model, config.target_layer_ids, 2, 64)
    ids, positions, expected = [], [], []
    for row, seq in enumerate(sequences):
        target, prefix, block, _, _, _ = _prefill_row(model, config, draft, seq)
        batch.load_row(row, target.cache, target.length)
        ids.append(block[:n])
        positions.append(torch.arange(len(prefix), len(prefix) + n))
        target.crop(len(prefix))
        expected.append(target.verify(block[:n]))
    logits, features = batch.step(torch.stack(ids), torch.stack(positions))
    for row, (ref_logits, ref_features) in enumerate(expected):
        torch.testing.assert_close(logits[row], ref_logits, atol=1e-4, rtol=0)
        torch.testing.assert_close(features[row], ref_features, atol=1e-4, rtol=0)


@torch.inference_mode()
def test_batch_draft_matches_single_request(models):
    model, config, draft = models
    sequences = _rows()
    batch = BatchDraft(draft, 2)
    seeds, features, lengths, expected = [], [], [], []
    for seq in sequences:
        target, prefix, block, logits, feat, seed = _prefill_row(model, config, draft, seq)
        batch.load_row(len(seeds))
        seeds.append(seed)
        features.append(feat)
        lengths.append(draft.length)
        target.crop(0)
        _, prefix_features = target.prefill_with_features(prefix)
        draft.prefill(prefix_features)
        expected.append(draft.propose(seed.reshape(1), feat))
    tokens, logits = batch.propose(torch.stack(seeds), torch.stack(features), torch.tensor(lengths),
                                   torch.full((2,), VERIFY_BLOCK_SIZE))
    for row, (ref_tokens, ref_logits) in enumerate(expected):
        torch.testing.assert_close(tokens[row], ref_tokens)
        torch.testing.assert_close(logits[row], ref_logits, atol=1e-4, rtol=0)


@torch.inference_mode()
def test_changing_one_row_does_not_change_another(models):
    model, config, draft = models
    sequences = _rows()
    target_batch = BatchTarget(model, config.target_layer_ids, 2, 64)
    draft_batch = BatchDraft(draft, 2)
    ids, positions, seeds, features, lengths = [], [], [], [], []
    for row, seq in enumerate(sequences):
        target, prefix, block, _, feat, seed = _prefill_row(model, config, draft, seq)
        target_batch.load_row(row, target.cache, target.length)
        draft_batch.load_row(row)
        ids.append(block)
        positions.append(torch.arange(len(prefix), len(prefix) + VERIFY_BLOCK_SIZE))
        seeds.append(seed)
        features.append(feat)
        lengths.append(draft.length)
    ids, positions = torch.stack(ids), torch.stack(positions)
    seeds, features, lengths = torch.stack(seeds), torch.stack(features), torch.tensor(lengths)
    logits, feats = target_batch.step(ids, positions)
    counts = torch.full((2,), VERIFY_BLOCK_SIZE)
    tokens, draft_logits = draft_batch.propose(seeds, features, lengths, counts)
    changed = ids.clone()
    changed[0] = (changed[0] + 1) % model.config.vocab_size
    other_logits, other_feats = target_batch.step(changed, positions)
    changed_seeds = seeds.clone()
    changed_seeds[0] = (changed_seeds[0] + 1) % model.config.vocab_size
    other_tokens, other_draft_logits = draft_batch.propose(changed_seeds, features, lengths, counts)
    torch.testing.assert_close(other_logits[1], logits[1])
    torch.testing.assert_close(other_feats[1], feats[1])
    torch.testing.assert_close(other_tokens[1], tokens[1])
    torch.testing.assert_close(other_draft_logits[1], draft_logits[1])
    assert not torch.equal(other_logits[0], logits[0])


def test_modal_batch_rejects_bad_args_before_remote(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("remote call")

    monkeypatch.setattr(modal_batch.prepare_batch, "remote", boom)
    monkeypatch.setattr(modal_batch.run_batch_bf16, "starmap", boom)
    monkeypatch.setattr(modal_batch.run_batch_bf16_a100, "starmap", boom)
    monkeypatch.setattr(modal_batch.run_batch_bf16_h100, "starmap", boom)
    monkeypatch.setattr(modal_batch.run_batch_int4, "starmap", boom)
    with pytest.raises(ValueError, match="precision"):
        modal_batch.main(precision="fp8")
    with pytest.raises(ValueError, match="batches"):
        modal_batch.main(batches="2")
    with pytest.raises(ValueError, match="batches"):
        modal_batch.main(precision="int4-g32", batches="1,3")
    with pytest.raises(ValueError, match="gpu"):
        modal_batch.main(gpu="T4")
    with pytest.raises(ValueError, match="L4"):
        modal_batch.main(precision="int4-g32", gpu="A100")
    with pytest.raises(ValueError, match="requests"):
        modal_batch.main(requests=47)
    with pytest.raises(ValueError, match="requests"):
        modal_batch.main(small=True, requests=96)
    with pytest.raises(ValueError, match="prefill"):
        modal_batch.main(prefill="rows")
    modal_batch._validate("bf16", "1,4,8,16,32,64")
    modal_batch._validate("bf16", "1", prefill="both")
    modal_batch._validate("bf16", "1", prefill="batch")
    modal_batch._validate("int4-g32", "16")
    modal_batch._validate("bf16", "64", gpu="H100", requests=96)


def test_cycle_prompts_in_order():
    prompts = list(range(48))
    assert modal_batch._cycle_prompts(prompts, 48) == prompts
    cycled = modal_batch._cycle_prompts(prompts, 50)
    assert cycled[:48] == prompts
    assert cycled[48:] == [0, 1]
    assert modal_batch._cycle_prompts(prompts, 96) == prompts + prompts


def test_project_hand_checked():
    rows = [
        dict(batch=1, plain_ms=10.0, verify_ms=20.0, draft_ms=10.0),
        dict(batch=4, plain_ms=16.0, verify_ms=24.0, draft_ms=12.0),
    ]
    got = project(rows, 4.0, 5.0)
    assert got[0]["plain_tok_s"] == pytest.approx(100.0)
    assert got[0]["spec_tok_s"] == pytest.approx(1000 * 4 / 35)
    assert got[0]["ratio"] == pytest.approx((1000 * 4 / 35) / 100)
    assert got[1]["plain_tok_s"] == pytest.approx(250.0)
    assert got[1]["spec_tok_s"] == pytest.approx(1000 * 16 / 41)
    assert got[1]["ratio"] == pytest.approx((1000 * 16 / 41) / 250)


def _prompts():
    return (
        [3, 7, 11, 9, 5],
        [1, 4, 6, 8, 10, 12, 14],
        [2, 8, 1, 4, 6, 8, 10, 12, 14],
        [9, 5, 2, 8],
        [4, 6, 8, 10, 12, 14, 16, 18, 3],
    )


def _plain_outputs(model, prompts, max_new, eos):
    target = HFModel(model)
    gen = torch.Generator().manual_seed(0)
    outputs = []
    for prompt in prompts:
        target.crop(0)
        tokens, _ = generate_plain(target, prompt, max_new, 0, gen, eos)
        outputs.append(tokens)
    return outputs


def _early_eos(model, prompts, max_new):
    outputs = _plain_outputs(model, prompts, max_new, ())
    for token in range(model.config.vocab_size):
        hits = sum(token in out for out in outputs)
        if 0 < hits < len(outputs):
            return {token}
    return {outputs[0][-1]}


@torch.inference_mode()
@pytest.mark.parametrize("slots", [1, 2, 3])
@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("max_new,eos", [(12, False), (12, True), (1, False)])
def test_generate_batch_matches_plain(models, slots, spec, max_new, eos):
    model, config, draft = models
    prompts = _prompts()
    eos_ids = _early_eos(model, prompts, max_new) if eos else set()
    expected = _plain_outputs(model, prompts, max_new, eos_ids)
    target = BatchTarget(model, config.target_layer_ids, slots, 64)
    single_target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    batch_draft = BatchDraft(draft, slots) if spec else None
    outputs, stats = generate_batch(
        target, single_target, prompts, max_new, eos_ids,
        draft=batch_draft, single_draft=draft if spec else None,
    )
    assert outputs == expected
    assert [row["tokens"] for row in stats["prompts"]] == [len(out) for out in outputs]
    assert sum(row["tokens"] for row in stats["prompts"]) == sum(len(out) for out in outputs)
    assert stats["decode_seconds"] == pytest.approx(stats["total_seconds"] - stats["prefill_seconds"])
    if spec:
        assert stats["drafted"] == BLOCK_SIZE * stats["row_rounds"]
        assert 0 <= stats["accepted"] <= stats["drafted"]
    else:
        assert stats["drafted"] == stats["accepted"] == 0
    if stats["rounds"]:
        assert stats["rounds"] <= stats["row_rounds"] <= stats["rounds"] * slots
    if eos:
        assert any(len(out) < max_new for out in outputs)


def test_generate_batch_rejects_bad_input(models):
    model, config, draft = models
    target = BatchTarget(model, config.target_layer_ids, 2, 64)
    single_target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    batch_draft = BatchDraft(draft, 2)
    with pytest.raises(ValueError):
        generate_batch(target, single_target, [[]], 4, ())
    with pytest.raises(ValueError):
        generate_batch(target, single_target, [list(range(60))], 8, ())
    with pytest.raises(ValueError):
        generate_batch(target, single_target, [[1, 2, 3]], 4, (), draft=batch_draft)
    with pytest.raises(ValueError):
        generate_batch(target, single_target, [[1, 2, 3]], 4, (), single_draft=draft)
    with pytest.raises(ValueError):
        generate_batch(target, single_target, [[1, 2, 3]], 4, (), arrivals=[0.0, 0.1])
    with pytest.raises(ValueError):
        generate_batch(target, single_target, [[1, 2, 3]], 4, (), arrivals=[-0.1])
    with pytest.raises(ValueError):
        generate_batch(target, single_target, [[1, 2, 3], [4, 5, 6]], 4, (), arrivals=[0.2, 0.1])


@torch.inference_mode()
@pytest.mark.parametrize("slots", [1, 3])
@pytest.mark.parametrize("spec", [False, True])
def test_generate_batch_arrivals_match_plain(models, slots, spec):
    model, config, draft = models
    prompts = _prompts()
    expected = _plain_outputs(model, prompts, 8, set())
    arrivals = [0.0, 0.0, 0.02, 0.03, 0.05]
    target = BatchTarget(model, config.target_layer_ids, slots, 64)
    single_target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    batch_draft = BatchDraft(draft, slots) if spec else None
    outputs, stats = generate_batch(
        target, single_target, prompts, 8, set(),
        draft=batch_draft, single_draft=draft if spec else None, arrivals=arrivals,
    )
    assert outputs == expected
    assert stats["decode_seconds"] == pytest.approx(
        stats["total_seconds"] - stats["prefill_seconds"] - stats["idle_seconds"])
    starts = []
    for arrival, row in zip(arrivals, stats["prompts"]):
        assert row["arrival_seconds"] == arrival
        assert arrival <= row["start_seconds"] <= row["first_token_seconds"] <= row["finish_seconds"]
        starts.append(row["start_seconds"])
    assert starts == sorted(starts)


@torch.inference_mode()
@pytest.mark.parametrize("spec", [False, True])
def test_generate_batch_arrivals_gap_empties_slots(models, spec):
    model, config, draft = models
    prompts = _prompts()[:3]
    expected = _plain_outputs(model, prompts, 1, set())
    arrivals = [0.0, 0.0, 0.04]
    target = BatchTarget(model, config.target_layer_ids, 1, 64)
    single_target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    batch_draft = BatchDraft(draft, 1) if spec else None
    outputs, stats = generate_batch(
        target, single_target, prompts, 1, set(),
        draft=batch_draft, single_draft=draft if spec else None, arrivals=arrivals,
    )
    assert outputs == expected
    assert stats["idle_seconds"] > 0
    assert stats["prompts"][2]["start_seconds"] >= arrivals[2]
    for arrival, row in zip(arrivals, stats["prompts"]):
        assert arrival <= row["start_seconds"] <= row["first_token_seconds"] <= row["finish_seconds"]
        assert row["max_gap_seconds"] == 0


@torch.inference_mode()
def test_batch_draft_counts_match_single_request(models):
    model, config, draft = models
    sequences = (
        torch.tensor([3, 7, 11, 9, 5, 2, 8, 1, 4, 6, 8, 10, 12, 14, 16]),
        torch.tensor([1, 4, 6, 8, 10, 12, 14, 16, 18, 3, 5, 7, 9, 11, 13, 15, 17, 19, 2]),
        torch.tensor([5, 2, 8, 1, 4, 6, 8, 10, 12, 14, 16, 3, 7, 11, 9]),
    )
    counts = (0, 3, 8)
    batch = BatchDraft(draft, 3)
    seeds, features, lengths, expected = [], [], [], []
    for seq, n in zip(sequences, counts):
        target, prefix, block, logits, feat, seed = _prefill_row(model, config, draft, seq)
        batch.load_row(len(seeds))
        padded = feat.new_zeros(VERIFY_BLOCK_SIZE, feat.shape[-1])
        if n:
            padded[:n] = feat[:n]
        seeds.append(seed)
        features.append(padded)
        lengths.append(draft.length)
        target.crop(0)
        _, prefix_features = target.prefill_with_features(prefix)
        draft.prefill(prefix_features)
        expected.append(draft.propose(seed.reshape(1), feat[:n]))
    tokens, logits = batch.propose(
        torch.stack(seeds), torch.stack(features), torch.tensor(lengths), torch.tensor(counts),
    )
    for row, (ref_tokens, ref_logits) in enumerate(expected):
        torch.testing.assert_close(tokens[row], ref_tokens)
        torch.testing.assert_close(logits[row], ref_logits, atol=1e-4, rtol=0)


def _pad_prompts(prompts, length):
    ids = torch.zeros(len(prompts), length, dtype=torch.long)
    lengths = torch.tensor([len(prompt) for prompt in prompts])
    for i, prompt in enumerate(prompts):
        ids[i, :len(prompt)] = torch.tensor(prompt)
    return ids, lengths


@torch.inference_mode()
def test_batch_prefill_matches_single_request(models):
    model, config, draft = models
    long = [3, 7, 11, 9, 5, 2, 8, 1, 4, 6, 8, 10]
    prompts = ([3, 7, 11], [1, 4, 6, 8, 10, 12, 14], [2, 8])
    rows = torch.tensor([0, 2, 3])
    target = BatchTarget(model, config.target_layer_ids, 4, 64)
    batch_draft = BatchDraft(draft, 4)
    held_keys = held_values = held_dkeys = held_dvalues = None
    for row in range(4):
        single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
        _, feat = single.prefill_with_features(torch.tensor(long))
        draft.prefill(feat)
        target.load_row(row, single.cache, single.length)
        batch_draft.load_row(row)
        if row == 1:
            held_keys = [keys[row].clone() for keys in target.cache.key_cache]
            held_values = [values[row].clone() for values in target.cache.value_cache]
            held_dkeys = [keys[row].clone() for keys in batch_draft.keys]
            held_dvalues = [values[row].clone() for values in batch_draft.values]
    ids, lengths = _pad_prompts(prompts, 16)
    logits, features = target.prefill(ids, lengths, rows)
    batch_draft.prefill(features, rows)
    for keys, saved in zip(target.cache.key_cache, held_keys):
        torch.testing.assert_close(keys[1], saved)
    for values, saved in zip(target.cache.value_cache, held_values):
        torch.testing.assert_close(values[1], saved)
    for keys, saved in zip(batch_draft.keys, held_dkeys):
        torch.testing.assert_close(keys[1], saved)
    for values, saved in zip(batch_draft.values, held_dvalues):
        torch.testing.assert_close(values[1], saved)
    step_ids = torch.zeros(4, 1, dtype=torch.long)
    step_pos = torch.zeros(4, 1, dtype=torch.long)
    seeds = torch.zeros(4, dtype=torch.long)
    prop_features = torch.zeros(4, VERIFY_BLOCK_SIZE, features.shape[-1])
    prop_lengths = torch.zeros(4, dtype=torch.long)
    expected_step = []
    expected_prop = []
    for i, (prompt, row) in enumerate(zip(prompts, rows.tolist())):
        single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
        ref_logits, ref_feat = single.prefill_with_features(torch.tensor(prompt))
        torch.testing.assert_close(logits[i], ref_logits, atol=1e-4, rtol=0)
        torch.testing.assert_close(features[i, :len(prompt)], ref_feat, atol=1e-4, rtol=0)
        seed = ref_logits.argmax()
        step_ids[row, 0] = seed
        step_pos[row, 0] = len(prompt)
        seeds[row] = seed
        prop_lengths[row] = len(prompt)
        expected_step.append(single._with_features(
            seed.reshape(1), single._positions[single.length:single.length + 1]))
        draft.prefill(ref_feat)
        expected_prop.append(draft.propose(
            seed.reshape(1), ref_feat.new_zeros(0, ref_feat.shape[-1])))
    got_step, got_feat = target.step(step_ids, step_pos)
    tokens, prop = batch_draft.propose(
        seeds, prop_features, prop_lengths, torch.zeros(4, dtype=torch.long))
    for i, row in enumerate(rows.tolist()):
        ref_step, ref_step_feat = expected_step[i]
        torch.testing.assert_close(got_step[row, 0], ref_step[0], atol=1e-4, rtol=0)
        torch.testing.assert_close(got_feat[row, 0], ref_step_feat[0], atol=1e-4, rtol=0)
        ref_tokens, ref_prop = expected_prop[i]
        torch.testing.assert_close(tokens[row], ref_tokens)
        torch.testing.assert_close(prop[row], ref_prop, atol=1e-4, rtol=0)


@torch.inference_mode()
@pytest.mark.parametrize("slots", [1, 3, 5])
@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("max_new,eos", [(12, False), (12, True), (1, False)])
def test_generate_batch_prefill_matches_plain(models, slots, spec, max_new, eos):
    model, config, draft = models
    prompts = _prompts()
    eos_ids = _early_eos(model, prompts, max_new) if eos else set()
    expected = _plain_outputs(model, prompts, max_new, eos_ids)
    target = BatchTarget(model, config.target_layer_ids, slots, 64)
    single_target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    batch_draft = BatchDraft(draft, slots) if spec else None
    outputs, stats = generate_batch(
        target, single_target, prompts, max_new, eos_ids,
        draft=batch_draft, single_draft=draft if spec else None, batch_prefill=True,
    )
    assert outputs == expected
    assert stats["prefill_groups"] >= 1
    assert stats["decode_seconds"] == pytest.approx(stats["total_seconds"] - stats["prefill_seconds"])


@torch.inference_mode()
@pytest.mark.parametrize("spec", [False, True])
def test_generate_batch_prefill_long_prompt(models, spec, monkeypatch):
    monkeypatch.setattr(batch, "PREFILL_LENGTH", 4)
    model, config, draft = models
    prompts = _prompts()
    expected = _plain_outputs(model, prompts, 8, set())
    target = BatchTarget(model, config.target_layer_ids, 3, 64)
    single_target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    batch_draft = BatchDraft(draft, 3) if spec else None
    outputs, stats = generate_batch(
        target, single_target, prompts, 8, set(),
        draft=batch_draft, single_draft=draft if spec else None, batch_prefill=True,
    )
    assert outputs == expected
    assert max(len(prompt) for prompt in prompts) > 4
    assert stats["prefill_groups"] >= 1


@torch.inference_mode()
@pytest.mark.parametrize("slots", [1, 3])
@pytest.mark.parametrize("spec", [False, True])
def test_generate_batch_prefill_arrivals_match_plain(models, slots, spec):
    model, config, draft = models
    prompts = _prompts()
    expected = _plain_outputs(model, prompts, 8, set())
    arrivals = [0.0, 0.0, 0.02, 0.03, 0.05]
    target = BatchTarget(model, config.target_layer_ids, slots, 64)
    single_target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    batch_draft = BatchDraft(draft, slots) if spec else None
    outputs, stats = generate_batch(
        target, single_target, prompts, 8, set(),
        draft=batch_draft, single_draft=draft if spec else None, arrivals=arrivals,
        batch_prefill=True,
    )
    assert outputs == expected
    starts = [row["start_seconds"] for row in stats["prompts"]]
    assert starts == sorted(starts)
    for arrival, row in zip(arrivals, stats["prompts"]):
        assert arrival <= row["start_seconds"] <= row["first_token_seconds"] <= row["finish_seconds"]



@torch.inference_mode()
@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("arrive", [False, True])
def test_small_batches_match_plain(models, spec, arrive):
    model, config, draft = models
    # Different lengths leave gaps, so requests have to move to lower rows.
    prompts = _prompts() * 2
    singles = _plain_outputs(model, prompts, 12, set())
    ends = {out[2 + i % 7] for i, out in enumerate(singles[:2])}
    expected = _plain_outputs(model, prompts, 12, ends)
    assert len({len(out) for out in expected}) > 1
    target = BatchTarget(model, config.target_layer_ids, 4, 64)
    single_target = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    batch_draft = BatchDraft(draft, 4) if spec else None
    sizes = []
    step = target.step
    def record_step(ids, positions, *, width):
        sizes.append(ids.shape[0])
        assert width == int(positions.max()) + 1
        return step(ids, positions, width=width)

    target.step = record_step
    outputs, stats = generate_batch(
        target, single_target, prompts, 12, ends, draft=batch_draft,
        single_draft=draft if spec else None, sizes=(1, 2, 4),
        arrivals=[0.01 * i for i in range(len(prompts))] if arrive else None,
    )
    assert outputs == expected
    assert stats["slot_rounds"] == sum(sizes)
    assert set(sizes) <= {1, 2, 4}
    if not arrive:
        assert len(set(sizes)) > 1
        assert stats["moves"] > 0


@torch.inference_mode()
def test_small_step_and_move_match_full_batch(models):
    model, config, draft = models
    seq = _rows()[1]
    single, prefix, block, _, feat, seed = _prefill_row(model, config, draft, seq)
    target, drafts = BatchTarget(model, config.target_layer_ids, 4, 64), BatchDraft(draft, 4)
    target.load_row(3, single.cache, single.length)
    drafts.load_row(3)
    positions = torch.arange(len(prefix), len(prefix) + VERIFY_BLOCK_SIZE)
    counts = torch.tensor([VERIFY_BLOCK_SIZE])
    one = (seed.reshape(1), feat[None], torch.tensor([draft.length]), counts)
    full = tuple(value.expand(4, *value.shape[1:]) for value in one)
    drafted = drafts.propose(*full)[1][3]
    checked = target.step(block.expand(4, -1), positions.expand(4, -1))[0][3]
    target.load_row(3, single.cache, single.length)
    drafts.load_row(3)
    target.move_row(3, 0)
    drafts.move_row(3, 0)
    torch.testing.assert_close(drafts.propose(*one)[1][0], drafted, atol=1e-4, rtol=0)
    torch.testing.assert_close(target.step(block[None], positions[None])[0][0], checked,
                               atol=1e-4, rtol=0)


@pytest.mark.parametrize("sizes", [(), (0, 2), (1,), (1, 4)])
def test_bad_sizes(models, sizes):
    model, config, _ = models
    target = BatchTarget(model, config.target_layer_ids, 2, 64)
    single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    with pytest.raises(ValueError, match="sizes"):
        generate_batch(target, single, [[1, 2, 3]], 4, (), sizes=sizes)


def test_compile_limit_fits_every_size(models, monkeypatch):
    # Wrappers of one method share PyTorch's limit of 8 graphs. Five sizes need 10.
    model, config, _ = models
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 8)
    monkeypatch.setattr(batch, "_compile", lambda fn: fn)
    BatchTarget(model, config.target_layer_ids, 16, 32, compile=True, sizes=(1, 2, 4, 8, 16))
    assert torch._dynamo.config.cache_size_limit >= 10


@torch.inference_mode()
@pytest.mark.parametrize("sizes", [None, (1, 2, 4)])
def test_grouped_attention_matches_plain(models, monkeypatch, sizes):
    import copy

    import grouped

    model, config, draft = models
    prompts = _prompts()
    expected = _plain_outputs(model, prompts, 12, set())
    # A copy, because switching changes the model for the other tests.
    fast = grouped.use_grouped_attention(copy.deepcopy(model))
    calls = []
    monkeypatch.setattr(batch, "grouped_attention",
                        lambda *args: (calls.append(1), grouped.grouped_attention(*args))[1])
    target = BatchTarget(fast, config.target_layer_ids, 4, 64)
    single = DFlashTarget(fast, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    outputs, stats = generate_batch(
        target, single, prompts, 12, set(), draft=BatchDraft(draft, 4, grouped=True),
        single_draft=draft, sizes=sizes)
    assert outputs == expected
    assert calls and stats["drafted"] > 0


@torch.inference_mode()
def test_grouped_draft_logits_match(models):
    model, config, draft = models
    _, _, _, _, feat, seed = _prefill_row(model, config, draft, _rows()[1])
    inputs = (seed.reshape(1), feat[None], torch.tensor([draft.length]),
              torch.tensor([VERIFY_BLOCK_SIZE]))
    logits = []
    for flag in (False, True):
        drafts = BatchDraft(draft, 1, grouped=flag)
        drafts.load_row(0)
        logits.append(drafts.propose(*inputs)[1])
    torch.testing.assert_close(logits[1], logits[0], atol=1e-5, rtol=1e-5)


@torch.inference_mode()
@pytest.mark.parametrize("capacity", [512, 4096])
def test_live_prefix_matches_static_after_rollback(models, monkeypatch, capacity):
    model, config, _ = models
    import dflash

    # Exercise the fixed-shape dispatch without requiring CUDA graph capture.
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None, raising=False)
    eager = DFlashTarget(model, config.target_layer_ids, capacity, block_size=VERIFY_BLOCK_SIZE)
    fixed = DFlashTarget(model, config.target_layer_ids, capacity, block_size=VERIFY_BLOCK_SIZE,
                         compile=True)
    draft = DSparkDraft(config, model, capacity).eval()
    static = DSparkDraft(config, model, capacity, compile=True).eval()
    static.load_state_dict(draft.state_dict())
    prefix = _rows()[0][:8]
    _, features = eager.prefill_with_features(prefix)
    fixed.prefill_with_features(prefix)
    draft.prefill(features)
    static.prefill(features)
    widths = []
    original = dflash.F.scaled_dot_product_attention

    def observe(q, k, v, *args, **kwargs):
        widths.append(k.shape[2])
        return original(q, k, v, *args, **kwargs)

    monkeypatch.setattr(dflash.F, "scaled_dot_product_attention", observe)
    for block in (torch.arange(8), torch.tensor([5, 7])):
        eager.crop(8)
        fixed.crop(8)
        widths.clear()
        actual = eager.verify(block)
        assert widths and set(widths) == {8 + len(block)}
        widths.clear()
        expected = fixed.verify(block)
        assert set(widths) == {capacity}
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    for fresh in (features[:0], features[:2]):
        widths.clear()
        actual = draft.propose(prefix[:1], fresh)
        assert set(widths) == {draft.length + BLOCK_SIZE}
        widths.clear()
        expected = static.propose(prefix[:1], fresh)
        assert set(widths) == {capacity + BLOCK_SIZE}
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("grouped", [False, True])
@torch.inference_mode()
def test_ragged_draft_width(models, monkeypatch, grouped):
    model, config, draft = models
    decoder = BatchDraft(draft, 2, grouped=grouped)
    widths = []
    original = decoder._attend

    def observe(attn, x, rope, visible, keys, values):
        widths.append((keys.shape[2], values.shape[2], visible.shape[-1]))
        return original(attn, x, rope, visible, keys, values)

    monkeypatch.setattr(decoder, "_attend", observe)
    args = (torch.tensor([2, 3]), torch.randn(2, 8, draft.fc.in_features),
            torch.tensor([4, 9]), torch.tensor([2, 1]))
    actual = decoder.propose(*args)
    assert set(widths) == {(10, 10, 10 + BLOCK_SIZE)}
    reference = decoder._propose(*args)
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)


def test_compiled_capacity_covers_padding():
    prompts = [("a", "code", [1]*12), ("b", "chat", [1]*20)]
    assert modal_batch._cache_capacity(prompts, 128) == 20 + 128 + VERIFY_BLOCK_SIZE
    assert modal_batch._cache_capacity(prompts, 32, batch.PREFILL_LENGTH) == 64


@torch.inference_mode()
@pytest.mark.parametrize("sizes", [None, (1, 2, 4)])
@pytest.mark.parametrize("batch_prefill", [False, True])
def test_round_inputs(models, sizes, batch_prefill):
    """The draft sees the last checked features of each request, and inputs stay contiguous."""
    model, config, draft = models
    target = BatchTarget(model, config.target_layer_ids, 4, 64)
    single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    drafts = BatchDraft(draft, 4)
    step, propose, move = target.step, drafts.propose, target.move_row
    last, seen = torch.zeros(4, VERIFY_BLOCK_SIZE, 0), []

    def checked_step(ids, positions, **kwargs):
        nonlocal last
        assert ids.is_contiguous() and positions.is_contiguous()
        logits, features = step(ids, positions, **kwargs)
        if last.shape[2] == 0:
            last = torch.zeros(4, *features.shape[1:])
        last[:len(ids)] = features
        return logits, features

    def checked_propose(seeds, features, lengths, counts, **kwargs):
        assert all(t.is_contiguous() for t in (seeds, features, lengths, counts))
        for row, count in enumerate(counts.tolist()):
            assert not features[row, count:].any()
            if count:
                torch.testing.assert_close(features[row, :count], last[row, :count])
                seen.append(count)
        return propose(seeds, features, lengths, counts, **kwargs)

    def checked_move(source, row):
        last[row] = last[source]
        move(source, row)

    target.step, drafts.propose, target.move_row = checked_step, checked_propose, checked_move
    prompts = _prompts() * 2
    # Answers of different lengths leave gaps, so requests have to move.
    singles = _plain_outputs(model, prompts, 12, set())
    ends = {out[2 + i % 7] for i, out in enumerate(singles[:2])}
    outputs, stats = generate_batch(target, single, prompts, 12, ends, draft=drafts, single_draft=draft,
                                    sizes=sizes, batch_prefill=batch_prefill)
    assert outputs == _plain_outputs(model, prompts, 12, ends)
    assert seen
    assert sizes is None or stats["moves"] > 0


@torch.inference_mode()
@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("sizes", [None, (1, 2, 4)])
@pytest.mark.parametrize("batch_prefill", [False, True])
def test_fewer_guesses_match_plain(models, k, sizes, batch_prefill):
    model, config, draft = models
    prompts = _prompts()
    eos_ids = _early_eos(model, prompts, 12)
    expected = _plain_outputs(model, prompts, 12, eos_ids)
    target = BatchTarget(model, config.target_layer_ids, 4, 64)
    single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    outputs, stats = generate_batch(target, single, prompts, 12, eos_ids, draft=BatchDraft(draft, 4),
                                    single_draft=draft, sizes=sizes, batch_prefill=batch_prefill, k=k)
    assert outputs == expected
    assert stats["row_rounds"] > 0
    assert stats["drafted"] == k * stats["row_rounds"]


@torch.inference_mode()
@pytest.mark.parametrize("k", [1, 3, 7])
def test_fewer_proposals_match_full_block(models, k):
    model, config, draft = models
    short, full = BatchDraft(draft, 2), BatchDraft(draft, 2)
    seeds, features, lengths = [], [], []
    counts = torch.tensor([k + 1, k])
    for row, seq in enumerate(_rows()):
        *_, feat, seed = _prefill_row(model, config, draft, seq)
        short.load_row(row)
        full.load_row(row)
        seeds.append(seed)
        features.append(feat)
        lengths.append(draft.length)
    seeds, features, lengths = torch.stack(seeds), torch.stack(features), torch.tensor(lengths)
    tokens, logits = short.propose(seeds, features[:, :k + 1].contiguous(), lengths, counts)
    ref_tokens, ref_logits = full.propose(seeds, features, lengths, counts)
    torch.testing.assert_close(tokens, ref_tokens[:, :k])
    torch.testing.assert_close(logits, ref_logits[:, :k], atol=1e-4, rtol=0)


@pytest.mark.parametrize("k", [0, 8, -1, True, 3.0, "3", None])
def test_bad_k(models, k):
    model, config, draft = models
    target = BatchTarget(model, config.target_layer_ids, 2, 64)
    single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    with pytest.raises(ValueError, match="k must"):
        generate_batch(target, single, [[1, 2, 3]], 4, (), draft=BatchDraft(draft, 2),
                       single_draft=draft, k=k)


def test_compile_limit_fits_every_size_and_width(models, monkeypatch):
    # Three sizes with a plain graph and four check widths each need 15 graphs.
    model, config, _ = models
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 8)
    monkeypatch.setattr(batch, "_compile", lambda fn: fn)
    BatchTarget(model, config.target_layer_ids, 4, 32, compile=True, sizes=(1, 2, 4), checks=4)
    assert torch._dynamo.config.cache_size_limit >= 15


def _scatter_write(cache, positions, states):
    index = positions[:, None, :, None].expand_as(states)
    cache[:states.shape[0]].scatter_(2, index, states.to(dtype=cache.dtype))


@pytest.mark.parametrize("rows,positions", [
    (4, [[1], [3], [0], [5]]),
    (4, [[0, 2, 5], [1, 3, 4], [2, 2, 6], [7, 0, 1]]),
    (2, [[1], [4]]),
    (2, [[0, 3, 6], [2, 5, 1]]),
    (2, [[7, 0, 3], [1, 1, 6]]),
])
def test_write_matches_scatter(rows, positions):
    torch.manual_seed(0)
    cache = torch.randn(4, 3, 8, 5)
    states = torch.randn(rows, 3, len(positions[0]), 5)
    positions = torch.tensor(positions)
    expected, got = cache.clone(), cache.clone()
    _scatter_write(expected, positions, states)
    batch._write(got, positions, states)
    assert torch.equal(got, expected)
    if rows < cache.shape[0]:
        assert torch.equal(got[rows:], cache[rows:])


def test_write_uses_index_put_not_scatter():
    from torch.utils._python_dispatch import TorchDispatchMode

    class Record(TorchDispatchMode):
        def __init__(self):
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(str(func))
            return func(*args, **(kwargs or {}))

    cache = torch.zeros(2, 2, 4, 3)
    positions = torch.tensor([[0, 2], [1, 3]])
    states = torch.ones(2, 2, 2, 3)
    with Record() as recorded:
        batch._write(cache, positions, states)
    assert not any("scatter" in op for op in recorded.ops)
    assert any("index_put_" in op for op in recorded.ops)


@pytest.mark.parametrize("compiled", [False, True])
@torch.inference_mode()
def test_greedy_ids_without_logit_stack(models, monkeypatch, compiled):
    _, _, draft = models
    decoder = BatchDraft(draft, 2)
    if compiled:
        # Exercise the graph output boundary on CPU without CUDA capture.
        monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None, raising=False)
        draft._compiled = draft.forward
        decoder._compiled = {2: decoder._propose}
    args = (torch.tensor([2, 3]), torch.randn(2, 8, draft.fc.in_features),
            torch.tensor([0, 0]), torch.tensor([2, 1]))
    seed, features = args[0][:1], args[1][0, :2]
    draft.length = 0
    expected, logits = draft.propose(seed, features)
    expected_batch, batch_logits = decoder.propose(*args)
    draft.length = 0
    stack = torch.stack

    def guard(tensors, *args, **kwargs):
        if tensors[0].is_floating_point() and tensors[0].shape[-1:] == logits.shape[-1:]:
            pytest.fail("greedy proposal stacked vocabulary logits")
        return stack(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "stack", guard)
    actual, probs = draft.sample(seed, features, 3, 0, None)
    assert probs is None
    assert torch.equal(actual, expected[:3])
    assert batch_logits.shape[:2] == expected_batch.shape
    assert torch.equal(decoder.propose(*args, return_logits=False), expected_batch)


@pytest.mark.parametrize("k", [None, 3, 7])
@torch.inference_mode()
def test_compiled_cache_width_switch(models, monkeypatch, k):
    model, config, draft = models
    widths = {"_with_features": [], "_propose": []}

    def compile_stub(fn):
        def call(*args, **kwargs):
            if fn.__name__ in widths:
                widths[fn.__name__].append(kwargs.get("width"))
            return fn(*args, **kwargs)
        return call

    monkeypatch.setattr(batch, "_compile", compile_stub)
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None, raising=False)
    single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    prompts = [[3, 7, 11], [2, 8, 1, 5], [6, 7]]

    def run(short):
        target = BatchTarget(model, config.target_layer_ids, 2, 64, compile=True, short_width=short)
        options = {}
        if k:
            options = dict(draft=BatchDraft(draft, 2, compile=True, short_width=short),
                           single_draft=draft, k=k)
        return generate_batch(target, single, prompts, 25, set(), **options)

    expected, _ = run(0)
    assert set(widths["_with_features"]) == {None}
    for values in widths.values():
        values.clear()
    actual, stats = run(16)
    assert expected == actual == _plain_outputs(model, prompts, 25, set())
    assert set(widths["_with_features"]) == {16, None}
    assert stats["short_target_rounds"] == widths["_with_features"].count(16)
    if k:
        assert set(widths["_propose"]) == {16, None}
        assert stats["short_draft_rounds"] == widths["_propose"].count(16)
        assert stats["short_target_rounds"] <= stats["short_draft_rounds"]


def test_graph_width_boundaries(models, monkeypatch):
    model, config, draft = models
    assert [batch._graph_width(n, 144) for n in (None, 143, 144, 145)] == [None, 144, 144, None]
    assert batch._graph_width(48, 0) is None
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 8)
    monkeypatch.setattr(batch, "_compile", lambda fn: fn)
    BatchTarget(model, config.target_layer_ids, 4, 64, compile=True, sizes=(1, 2, 4),
                checks=4, short_width=16)
    assert torch._dynamo.config.cache_size_limit >= 30
    for bad in (-1, True, 1.5, 64, 65):
        with pytest.raises(ValueError, match="short_width"):
            BatchDraft(draft, 2, compile=True, short_width=bad)


def test_draft_graph_budget_independent_of_target(models, monkeypatch):
    _, _, draft = models
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 8)
    monkeypatch.setattr(batch, "_compile", lambda fn: fn)
    BatchDraft(draft, 16, compile=True, sizes=(1, 2, 4, 8), short_width=16)
    # Five row counts, two cache widths, IDs or full diagnostic logits.
    assert torch._dynamo.config.cache_size_limit >= 20


@pytest.mark.parametrize("k", [3, 7])
@torch.inference_mode()
def test_draft_prefix_boundary(models, monkeypatch, k):
    _, _, draft = models
    monkeypatch.setattr(batch, "_compile", lambda fn: fn)
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None, raising=False)
    decoder = BatchDraft(draft, 2, compile=True, grouped=True, short_width=16)
    # One row writes padded context beyond the prefix. The other commits its last slot.
    args = (torch.tensor([2, 3]), torch.randn(2, k + 1, draft.fc.in_features),
            torch.tensor([16, 16 - k]), torch.tensor([0, k]))
    expected = decoder.propose(*args)
    actual = decoder.propose(*args, width=16)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("target_capacity,draft_capacity", [(28, None), (28, 28), (64, 28)])
@pytest.mark.parametrize("sizes", [None, (1, 2, 4)])
@torch.inference_mode()
def test_grouped_prefill_fits_short_cache(models, target_capacity, draft_capacity, sizes):
    model, config, _ = models
    target = BatchTarget(model, config.target_layer_ids, 4, target_capacity)
    single = DFlashTarget(model, config.target_layer_ids, target_capacity,
                          block_size=VERIFY_BLOCK_SIZE)
    options = {}
    if draft_capacity:
        draft = DSparkDraft(config, model, max_len=draft_capacity).eval()
        options = dict(draft=BatchDraft(draft, 4), single_draft=draft)
    prompts = [[3], [5, 7], [9], [4, 2], [8]]
    # Two prompt positions, 18 new tokens and eight verification positions.
    for limit in (1, 18):
        outputs, _ = generate_batch(target, single, prompts, limit, set(), sizes=sizes,
                                    batch_prefill=True, **options)
        assert outputs == _plain_outputs(model, prompts, limit, set())
    with pytest.raises(ValueError, match="max_len"):
        generate_batch(target, single, prompts, 19, set(), sizes=sizes,
                       batch_prefill=True, **options)
