import pytest
import torch

from batch import BatchDraft, BatchTarget
from dflash import DFlashTarget
from dspark import VERIFY_BLOCK_SIZE, DSparkDraft
from parity_dspark import tiny_models
from probe_batch import project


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
    tokens, logits = batch.propose(torch.stack(seeds), torch.stack(features), torch.tensor(lengths))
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
    tokens, draft_logits = draft_batch.propose(seeds, features, lengths)
    changed = ids.clone()
    changed[0] = (changed[0] + 1) % model.config.vocab_size
    other_logits, other_feats = target_batch.step(changed, positions)
    changed_seeds = seeds.clone()
    changed_seeds[0] = (changed_seeds[0] + 1) % model.config.vocab_size
    other_tokens, other_draft_logits = draft_batch.propose(changed_seeds, features, lengths)
    torch.testing.assert_close(other_logits[1], logits[1])
    torch.testing.assert_close(other_feats[1], feats[1])
    torch.testing.assert_close(other_tokens[1], tokens[1])
    torch.testing.assert_close(other_draft_logits[1], draft_logits[1])
    assert not torch.equal(other_logits[0], logits[0])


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
