import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import modal_edit_models


def test_parse_models_default_and_unknown():
    assert modal_edit_models.parse_models("") == list(modal_edit_models.MODELS)
    assert modal_edit_models.parse_models("Qwen3-Coder-30B-A3B-Instruct") == [
        "Qwen3-Coder-30B-A3B-Instruct"
    ]
    with pytest.raises(ValueError, match="Unknown model"):
        modal_edit_models.parse_models("Qwen3-8B")


def test_main_validates_models_before_remote(monkeypatch, tmp_path):
    def boom(*_args, **_kwargs):
        raise AssertionError("remote call")

    monkeypatch.setattr(modal_edit_models.prepare, "spawn", boom)
    monkeypatch.setattr(modal_edit_models.prepare, "remote", boom)
    monkeypatch.setattr(modal_edit_models.answer, "remote", boom)
    with pytest.raises(ValueError, match="Unknown model"):
        modal_edit_models.main(str(tmp_path / "lookup-missing"), models="not-a-model")


def test_lookup_id_order(tmp_path):
    folder = tmp_path / "lookup-order"
    folder.mkdir()
    problems = json.loads(Path(modal_edit_models.ROOT / "bench" / "edits.json").read_text())["problems"]
    real = [str(row["id"]) for row in problems]
    ordered = [real[1], real[0], *real[2:50]]
    (folder / "edits.json").write_text(json.dumps(dict(
        prompts=[dict(id=pid, prompt_ids=[1]) for pid in ordered],
        runs=[],
    )))
    loaded = modal_edit_models.load_lookup_problems(folder)
    assert [row["id"] for row in loaded] == ordered
    assert loaded[0]["id"] == real[1]
    assert loaded[0]["before"] == problems[1]["before"]


def test_greedy_config_turns_off_penalty_and_sampling():
    cfg = SimpleNamespace(
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        repetition_penalty=1.05,
        min_p=0.1,
        num_beams=1,
    )
    got = modal_edit_models.greedy_config(cfg)
    assert got.do_sample is False
    assert got.temperature is None
    assert got.top_p is None
    assert got.top_k is None
    assert got.repetition_penalty == 1.0
    assert got.min_p is None
    assert cfg.repetition_penalty == 1.05


def test_prepare_greedy_keeps_penalty_off_on_tiny_model():
    from transformers import GenerationConfig
    from parity_dspark import tiny_models

    net, _config = tiny_models()
    net.generation_config = GenerationConfig(
        do_sample=True,
        temperature=0.7,
        repetition_penalty=1.05,
        transformers_version="4.57.6",
        eos_token_id=1,
    )
    tokenizer = SimpleNamespace(eos_token_id=1, pad_token_id=0)
    _eos_ids, kwargs, effective = modal_edit_models.prepare_greedy(net, tokenizer)
    assert effective.do_sample is False
    assert effective.repetition_penalty == 1.0
    assert kwargs["use_model_defaults"] is False
    assert net.generation_config.do_sample is False
    assert net.generation_config.repetition_penalty == 1.0
