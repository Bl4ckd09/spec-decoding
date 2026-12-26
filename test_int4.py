import json
import sys
import types

import pytest
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

import int4
import modal_dspark
import probe_int4
import report_dflash


def _tiny_target(num_hidden_layers=2):
    cfg = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(cfg).eval()


def _install_torchao_stub(monkeypatch):
    calls = []

    class FakeInt4WeightOnlyConfig:
        def __init__(self, *, group_size, use_hqq=False, set_inductor_config=True):
            self.group_size = group_size
            self.use_hqq = use_hqq
            self.set_inductor_config = set_inductor_config

    def fake_quantize_(model, config, filter_fn):
        matched = [fqn for fqn, mod in model.named_modules() if filter_fn(mod, fqn)]
        calls.append(dict(config=config, matched=matched, grad_enabled=torch.is_grad_enabled()))

    torchao_mod = types.ModuleType("torchao")
    quant_mod = types.ModuleType("torchao.quantization")
    quant_mod.Int4WeightOnlyConfig = FakeInt4WeightOnlyConfig
    quant_mod.quantize_ = fake_quantize_
    torchao_mod.quantization = quant_mod
    monkeypatch.setitem(sys.modules, "torchao", torchao_mod)
    monkeypatch.setitem(sys.modules, "torchao.quantization", quant_mod)
    return calls


def test_quantise_target_filters_all_linears_except_lm_head(monkeypatch):
    calls = _install_torchao_stub(monkeypatch)
    model = _tiny_target(num_hidden_layers=2)
    expected_linears = [
        fqn for fqn, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and fqn != "lm_head"
    ]
    assert len(expected_linears) == 14
    assert isinstance(model.lm_head, nn.Linear)

    count = int4.quantise_target(model, group_size=32, hqq=True)
    assert count == 14
    assert len(calls) == 1
    call = calls[0]
    assert call["grad_enabled"] is False
    assert call["config"].group_size == 32
    assert call["config"].use_hqq is True
    assert call["config"].set_inductor_config is False
    assert call["matched"] == expected_linears
    assert "lm_head" not in call["matched"]


def test_quantise_target_raises_on_wrong_layer_count(monkeypatch):
    _install_torchao_stub(monkeypatch)
    model = _tiny_target(num_hidden_layers=2)
    model.extra_linear = nn.Linear(4, 4)
    with pytest.raises(RuntimeError, match="Expected 14 quantised layers, got 15"):
        int4.quantise_target(model)


@pytest.mark.parametrize(
    ("backend", "target_bits"),
    [
        ("hf", 8),
        ("both", 8),
        ("llama", 4),
        ("both", 4),
    ],
)
def test_modal_dspark_rejects_invalid_target_bits_or_backend(backend, target_bits):
    with pytest.raises(ValueError):
        modal_dspark._run(False, backend, target_bits=target_bits)


def test_modal_dspark_sweep_rejects_invalid_target_bits():
    with pytest.raises(ValueError, match="target_bits"):
        modal_dspark._run_dspark_sweep("run-id", [], None, target_bits=8)


def test_probe_int4_select_variants():
    all_names = [v[0] for v in probe_int4._select_variants("")]
    assert all_names == ["bf16", "int4-g32", "int4-g32-hqq", "int4-g128"]

    subset = probe_int4._select_variants("int4-g32-hqq")
    assert [v[0] for v in subset] == ["bf16", "int4-g32-hqq"]
    assert subset[1] == ("int4-g32-hqq", 32, True)

    with pytest.raises(ValueError, match="Unknown variants"):
        probe_int4._select_variants("int4-g64")


def test_report_reads_dspark_int4_folder(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "dspark-int4-20261226T000000Z-deadbeef"
    folder.mkdir()

    def save(variant, k, rows):
        (folder / f"hf-compiled-dspark_qwen3_8b_block7-{variant}-k{k}-t0.0.json").write_text(
            json.dumps(rows)
        )

    def make_rows(variant, k, seconds):
        return [
            dict(
                backend="hf-compiled",
                precision="int4-g32",
                draft="dspark_qwen3_8b_block7",
                variant=variant,
                k=k,
                temperature=0.0,
                prompt=f"{kind}-0",
                kind=kind,
                tokens=4,
                token_ids=[1, 2, 3, 4],
                decode_seconds=seconds,
                rounds=1 if k else 4,
                drafted=k,
                accepted=3 if k else 0,
            )
            for kind in ("chat", "code")
        ]

    save("plain_start", 0, make_rows("plain_start", 0, 2.0))
    save("plain_end", 0, make_rows("plain_end", 0, 2.0))
    save("spec", 7, make_rows("spec", 7, 0.5))
    save("metrics", 0, [dict(
        draft="dspark_qwen3_8b_block7",
        precision="int4-g32",
        target_weight_memory_bytes=5_500_000_000,
        repeats=60,
        draft_propose_wall_ms=1.5,
        target_verify_wall_ms=35.7,
    )])

    output = tmp_path / "summaries"
    monkeypatch.setattr(report_dflash, "RESULTS", output)
    monkeypatch.setattr(sys, "argv", ["report_dflash.py", str(folder)])
    report_dflash.main()

    summary_path = output / "dspark_int4_summary.json"
    assert summary_path.is_file()
    assert not (output / "dspark_summary.json").exists()
    summary = json.loads(summary_path.read_text())
    assert summary["draft"] == "dspark_qwen3_8b_block7"
    assert summary["baselines"]["compiled"]["precision"] == "int4-g32"
    assert summary["spec"][0]["precision"] == "int4-g32"
    assert summary["spec"][0]["speedup_vs_compiled_plain"] == 4.0
    assert summary["metrics"]["precision"] == "int4-g32"
    assert summary["metrics"]["target_weight_memory_bytes"] == 5_500_000_000

    out = capsys.readouterr().out
    assert "int4-g32" in out
    assert "Median pass wall time (60 repeats): draft 1.50 ms, target verify 35.70 ms" in out
