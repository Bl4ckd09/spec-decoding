import pytest
import torch

from batch import BatchDraft, BatchTarget, generate_batch
from dflash import DFlashTarget
from dspark import VERIFY_BLOCK_SIZE
from test_batch import _plain_outputs, _prompts, models
import modal_probe_attention as probe
from report_prefill_groups import summarize_record

SETTINGS = ((4, 1), (8, 1), (4, 4), (8, 8), (16, 16))


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _queue():
    return _prompts() * 4


def _first_eos(model, prompts):
    ones = _plain_outputs(model, prompts, 1, set())
    eos = {ones[0][0]}
    assert any(out[0] in eos for out in ones)
    assert any(out[0] not in eos for out in ones)
    return eos


def _run(models, spec, prefill_rows=4, refill_at=1, slots=16, prompts=None, max_new=8, eos=None):
    model, config, draft = models
    prompts = _queue() if prompts is None else prompts
    eos_ids = set() if eos is None else eos
    target = BatchTarget(model, config.target_layer_ids, slots, 64)
    single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    return generate_batch(
        target, single, prompts, max_new, eos_ids,
        draft=BatchDraft(draft, slots) if spec else None, single_draft=draft if spec else None,
        batch_prefill=True, prefill_rows=prefill_rows, refill_at=refill_at,
    )


@torch.inference_mode()
@pytest.mark.parametrize("prefill_rows,refill_at", SETTINGS)
@pytest.mark.parametrize("spec", [False, True])
def test_settings_match_default(models, spec, prefill_rows, refill_at):
    prompts = _queue()
    eos = _first_eos(models[0], prompts)
    expected = _plain_outputs(models[0], prompts, 8, eos)
    assert any(len(out) == 1 for out in expected)
    assert len({len(prompt) for prompt in prompts}) > 1
    assert len(prompts) > 16
    outputs, stats = _run(models, spec, prefill_rows, refill_at, eos=eos)
    default, _ = _run(models, spec, eos=eos)
    assert outputs == expected == default
    assert stats["prefill_rows"] == prefill_rows
    assert stats["refill_at"] == refill_at
    assert all(out is not None for out in outputs)


@torch.inference_mode()
@pytest.mark.parametrize("spec", [False, True])
def test_refill_at_lowers_reads(models, spec):
    prompts = _queue()
    # Token 18 ends requests at lengths 3, 4 and 12, so slots free one by one.
    _, eager = _run(models, spec, 4, 1, slots=4, max_new=12, eos={18})
    _, waited = _run(models, spec, 4, 4, slots=4, max_new=12, eos={18})
    assert waited["prefill_groups"] < eager["prefill_groups"]


@torch.inference_mode()
def test_defaults_keep_previous_groups(models):
    model, config, _ = models
    prompts = _prompts()
    target = BatchTarget(model, config.target_layer_ids, 5, 64)
    single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    groups = []
    prefill = target.prefill

    def record(ids, lengths, rows):
        groups.append((ids.shape[0], tuple(rows.tolist()), tuple(lengths.tolist())))
        return prefill(ids, lengths, rows)

    target.prefill = record
    generate_batch(target, single, prompts, 4, set(), batch_prefill=True)
    default = list(groups)
    groups.clear()
    generate_batch(target, single, prompts, 4, set(), batch_prefill=True, prefill_rows=4, refill_at=1)
    assert groups == default
    assert default[0][0] == 4
    assert default[1][0] == 1


@torch.inference_mode()
def test_all_first_token_eos_finishes(models):
    prompts = _queue()
    ones = _plain_outputs(models[0], prompts, 1, set())
    eos = {token for out in ones for token in out}
    outputs, stats = _run(models, False, 16, 16, max_new=8, eos=eos)
    assert outputs == [[out[0]] for out in ones]
    assert stats["rounds"] == 0
    assert all(row["tokens"] == 1 for row in stats["prompts"])


@pytest.mark.parametrize("kwargs,match", [
    (dict(prefill_rows=2, batch_prefill=True), "prefill_rows"),
    (dict(prefill_rows=True, batch_prefill=True), "prefill_rows"),
    (dict(refill_at=0, batch_prefill=True), "refill_at"),
    (dict(refill_at=3, batch_prefill=True), "refill_at"),
    (dict(refill_at=True, batch_prefill=True), "refill_at"),
    (dict(prefill_rows=8), "batch_prefill"),
    (dict(refill_at=2), "batch_prefill"),
    (dict(prefill_rows=8, batch_prefill=True, arrivals=[0.0]), "arrivals or sizes"),
    (dict(refill_at=2, batch_prefill=True, sizes=(1, 2)), "arrivals or sizes"),
])
def test_bad_prefill_group_args(models, kwargs, match):
    model, config, _ = models
    target = BatchTarget(model, config.target_layer_ids, 2, 64)
    single = DFlashTarget(model, config.target_layer_ids, 64, block_size=VERIFY_BLOCK_SIZE)
    with pytest.raises(ValueError, match=match):
        generate_batch(target, single, [[1, 2, 3]], 4, (), **kwargs)


def test_groups_rejects_bad_settings_before_remote(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("remote call")

    monkeypatch.setattr(probe.prepare, "remote", boom)
    monkeypatch.setattr(probe.prefill_groups, "starmap", boom)
    with pytest.raises(ValueError, match="settings"):
        probe.groups(settings="4")
    with pytest.raises(ValueError, match="settings"):
        probe.groups(settings="4:1,4:1")
    with pytest.raises(ValueError, match="prefill_rows"):
        probe.groups(settings="2:1")
    with pytest.raises(ValueError, match="refill_at"):
        probe.groups(settings="4:0")
    with pytest.raises(ValueError, match="refill_at"):
        probe.groups(sizes="4x8", settings="4:8")
    with pytest.raises(ValueError, match="k must"):
        probe.groups(k=0)


def _record_run(kind, setting, seconds, reads, rounds, row_rounds, tokens=10):
    outputs = [[1] * tokens, [2] * tokens]
    stats = dict(total_seconds=seconds, decode_seconds=seconds / 2, prefill_seconds=seconds / 4,
                 rounds=rounds, row_rounds=row_rounds, prefill_groups=reads,
                 prompts=[dict(tokens=tokens)] * 2)
    return dict(kind=kind, prefill_rows=setting[0], refill_at=setting[1], outputs=outputs, stats=stats)


def test_report_hand_checked():
    settings = [(4, 1), (8, 1)]
    first = []
    for setting, seconds, reads in ((settings[0], 2.0, 4), (settings[1], 1.0, 2)):
        for kind in ("plain", "spec"):
            first.append(_record_run(kind, setting, seconds, reads, 5, 8))
    runs = first + list(reversed(first))
    record = dict(batch=2, requests=2, settings=settings, runs=runs, compare={
        kind: {
            "4:1": dict(n_differ=0, max_logit_gap=None),
            "8:1": dict(n_differ=0, max_logit_gap=None),
        } for kind in ("plain", "spec")
    })
    rows = summarize_record(record)
    assert [(row["kind"], row["prefill_rows"], row["refill_at"]) for row in rows] == [
        ("plain", 4, 1), ("plain", 8, 1), ("spec", 4, 1), ("spec", 8, 1)]
    assert rows[0]["total_tok_s"] == (10.0, [10.0, 10.0])
    assert rows[1]["total_tok_s"] == (20.0, [20.0, 20.0])
    assert rows[1]["ratio"] == pytest.approx(2.0)
    assert rows[0]["prompt_reads"] == 4
    assert rows[1]["prompts_per_read"] == 1.0
    assert rows[0]["prefill_seconds"] == 0.5
    assert rows[0]["decode_seconds"] == 1.0
    assert rows[0]["mean_active_slots"] == pytest.approx(1.6)
    record["runs"] = record["runs"][:-1]
    with pytest.raises(ValueError, match="missing"):
        summarize_record(record)
