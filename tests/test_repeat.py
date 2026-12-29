import json
import subprocess
import sys

import pytest

import modal_dflash
import modal_repeat
import report_repeat
import repeat_evidence as evidence


def _write_repeat_folder(root, repeat_specs, *, precision="bf16", k=7):
    """Create r0, r1, ... folders from a list of per-repeat prompt measurements.

    repeat_specs[r] is a list of dicts:
      prompt, kind, tokens, eager_s, compiled_s, spec_s, drafted, accepted
    """
    for r_idx, entries in enumerate(repeat_specs):
        r_dir = root / f"r{r_idx}"
        r_dir.mkdir(parents=True, exist_ok=True)
        configs = [
            ("hf", "plain", 0, "eager_s"),
            ("hf-compiled", "plain", 0, "compiled_s"),
            ("hf-compiled", "spec", k, "spec_s"),
        ]
        for backend, variant, cfg_k, sec_key in configs:
            rows = []
            for seed, item in enumerate(entries):
                if sec_key not in item:
                    continue
                seconds = item[sec_key]
                tokens = item["tokens"]
                rows.append(
                    dict(
                        backend=backend,
                        target="Qwen3-8B",
                        draft="dspark_qwen3_8b_block7",
                        precision=precision,
                        variant=variant,
                        k=cfg_k,
                        temperature=0.0,
                        prompt=item["prompt"],
                        kind=item["kind"],
                        tokens=tokens, token_ids=[1] * tokens, seed=seed,
                        decode_seconds=seconds,
                        decode_tokens_per_second=tokens / seconds,
                        drafted=item.get("drafted", 0) if cfg_k else 0,
                        accepted=item.get("accepted", 0) if cfg_k else 0,
                        rounds=tokens - item.get("accepted", 0) - 1 if cfg_k else tokens,
                    )
                )
            path = r_dir / f"{backend}-dspark_qwen3_8b_block7-{variant}-k{cfg_k}-t0.0.json"
            path.write_text(json.dumps(rows))


    prompts = [(item["prompt"], item["kind"], [1, 2]) for item in repeat_specs[0]]
    config = dict(precision=precision, repeats=len(repeat_specs), k=k, limit=128, small=False,
                  prompts=evidence.prompt_records(prompts), source={"commit": "a"*40, "files": {"test.py": "d"*64}},
                  target_revision="b"*40, draft_revision="c"*40)
    workers = []
    for idx in range(len(repeat_specs)):
        files = {p.name: evidence.digest(p.read_bytes()) for p in (root / f"r{idx}").glob("*.json")}
        workers.append(dict(run=f"{root.name}-r{idx}", files=files, config_sha256=evidence.digest(config),
                            device="cpu", packages={"torch": "fixture"}))
    evidence.seal(root, config, workers)


def test_pooled_speedup_is_exact(tmp_path):
    folder = tmp_path / "repeat-bf16-test"
    repeat_specs = [
        [
            dict(prompt="code-0", kind="code", tokens=100, eager_s=4.0, compiled_s=2.0, spec_s=1.0, drafted=70, accepted=56),
            dict(prompt="code-1", kind="code", tokens=120, eager_s=6.0, compiled_s=3.0, spec_s=1.5, drafted=70, accepted=42),
            dict(prompt="chat-0", kind="chat", tokens=80, eager_s=4.0, compiled_s=2.0, spec_s=1.0, drafted=70, accepted=35),
            dict(prompt="chat-1", kind="chat", tokens=100, eager_s=6.0, compiled_s=3.0, spec_s=1.5, drafted=70, accepted=28),
        ],
        [
            dict(prompt="code-0", kind="code", tokens=100, eager_s=5.0, compiled_s=2.5, spec_s=1.25, drafted=70, accepted=49),
            dict(prompt="code-1", kind="code", tokens=120, eager_s=7.0, compiled_s=3.5, spec_s=1.75, drafted=70, accepted=35),
            dict(prompt="chat-0", kind="chat", tokens=80, eager_s=3.0, compiled_s=1.5, spec_s=0.75, drafted=70, accepted=28),
            dict(prompt="chat-1", kind="chat", tokens=100, eager_s=5.0, compiled_s=2.5, spec_s=1.25, drafted=70, accepted=21),
        ],
    ]
    _write_repeat_folder(folder, repeat_specs)
    summary = report_repeat.summarize(folder)

    # All prompts: total tokens = 800, eager_s = 40.0 (20 tok/s), compiled_s = 20.0 (40 tok/s), spec_s = 10.0 (80 tok/s)
    spec = summary["configs"]["dspark_k7"]
    assert spec["speed_per_repeat"] == pytest.approx([80.0, 80.0])
    assert spec["speed_mean"] == pytest.approx(80.0)
    assert spec["speed_min"] == pytest.approx(80.0)
    assert spec["speed_max"] == pytest.approx(80.0)
    assert spec["speedup_vs_eager_plain"]["pooled"] == pytest.approx(4.0)
    assert spec["speedup_vs_compiled_plain"]["pooled"] == pytest.approx(2.0)
    assert spec["acceptance_pooled"] == pytest.approx((56 + 42 + 35 + 28 + 49 + 35 + 28 + 21) / (8 * 70))

    # Code only: r0 tokens=220, spec_s=2.5 (88 tok/s); r1 tokens=220, spec_s=3.0 (73.333 tok/s)
    code_spec = summary["by_kind"]["code"]["configs"]["dspark_k7"]
    assert code_spec["speed_per_repeat"] == pytest.approx([220 / 2.5, 220 / 3.0])
    assert code_spec["speedup_vs_compiled_plain"]["pooled"] == pytest.approx((440 / 5.5) / (440 / 11.0))


def test_ci_collapses_when_every_prompt_has_same_speedup(tmp_path):
    folder = tmp_path / "repeat-bf16-constant"
    # Give prompts different absolute speeds, but identical speedup (2.5x vs compiled, 4.0x vs eager).
    base_times_code = [0.5, 1.0, 1.5, 2.5, 3.0, 4.0]
    base_times_chat = [0.8, 1.2, 2.0, 2.8, 3.6, 5.0]
    repeat_specs = []
    for scale in (1.0, 1.1, 0.9):
        entries = []
        for i, t in enumerate(base_times_code):
            spec_s = t * scale
            entries.append(dict(
                prompt=f"code-{i}", kind="code", tokens=128,
                spec_s=spec_s, compiled_s=2.5 * spec_s, eager_s=4.0 * spec_s,
                drafted=70, accepted=42,
            ))
        for i, t in enumerate(base_times_chat):
            spec_s = t * scale
            entries.append(dict(
                prompt=f"chat-{i}", kind="chat", tokens=128,
                spec_s=spec_s, compiled_s=2.5 * spec_s, eager_s=4.0 * spec_s,
                drafted=70, accepted=35,
            ))
        repeat_specs.append(entries)

    _write_repeat_folder(folder, repeat_specs)
    summary = report_repeat.summarize(folder)

    for scope in (summary, summary["by_kind"]["code"], summary["by_kind"]["chat"]):
        spec = scope["configs"]["dspark_k7"]
        for key, expected in (("speedup_vs_compiled_plain", 2.5), ("speedup_vs_eager_plain", 4.0)):
            assert spec[key]["pooled"] == pytest.approx(expected, abs=1e-12)
            lo, hi = spec[key]["ci95"]
            assert lo == pytest.approx(expected, abs=1e-12)
            assert hi == pytest.approx(expected, abs=1e-12)


def test_ci_contains_point_value_when_speedups_vary(tmp_path):
    folder = tmp_path / "repeat-bf16-varying"
    code_ratios = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    chat_ratios = [1.4, 1.8, 2.2, 2.6, 3.2, 3.8]
    repeat_specs = []
    for scale in (1.0, 1.05, 0.95):
        entries = []
        for i, ratio in enumerate(code_ratios):
            spec_s = (1.0 + 0.2 * i) * scale
            entries.append(dict(
                prompt=f"code-{i}", kind="code", tokens=128,
                spec_s=spec_s, compiled_s=ratio * spec_s, eager_s=(ratio + 1.0) * spec_s,
                drafted=70, accepted=35 + i,
            ))
        for i, ratio in enumerate(chat_ratios):
            spec_s = (1.1 + 0.15 * i) * scale
            entries.append(dict(
                prompt=f"chat-{i}", kind="chat", tokens=128,
                spec_s=spec_s, compiled_s=ratio * spec_s, eager_s=(ratio + 1.2) * spec_s,
                drafted=70, accepted=30 + i,
            ))
        repeat_specs.append(entries)

    _write_repeat_folder(folder, repeat_specs)
    summary = report_repeat.summarize(folder)

    for scope in (summary, summary["by_kind"]["code"], summary["by_kind"]["chat"]):
        spec = scope["configs"]["dspark_k7"]
        for key in ("speedup_vs_compiled_plain", "speedup_vs_eager_plain"):
            pooled = spec[key]["pooled"]
            lo, hi = spec[key]["ci95"]
            assert lo < pooled < hi


def test_same_seed_gives_same_interval(tmp_path):
    folder = tmp_path / "repeat-bf16-seed"
    repeat_specs = [
        [
            dict(prompt=f"code-{i}", kind="code", tokens=128, spec_s=1.0, compiled_s=1.5 + 0.5 * i, eager_s=3.0 + 0.5 * i, drafted=70, accepted=40)
            for i in range(6)
        ] + [
            dict(prompt=f"chat-{i}", kind="chat", tokens=128, spec_s=1.0, compiled_s=1.4 + 0.4 * i, eager_s=2.8 + 0.4 * i, drafted=70, accepted=35)
            for i in range(6)
        ]
    ]
    _write_repeat_folder(folder, repeat_specs)
    first = report_repeat.summarize(folder, seed=123)
    second = report_repeat.summarize(folder, seed=123)

    for scope_a, scope_b in (
        (first, second),
        (first["by_kind"]["code"], second["by_kind"]["code"]),
        (first["by_kind"]["chat"], second["by_kind"]["chat"]),
    ):
        for key in ("speedup_vs_compiled_plain", "speedup_vs_eager_plain"):
            assert scope_a["configs"]["dspark_k7"][key]["ci95"] == scope_b["configs"]["dspark_k7"][key]["ci95"]


def test_missing_prompt_in_one_repeat_raises(tmp_path):
    folder = tmp_path / "repeat-bf16-missing"
    full = [
        dict(prompt="code-0", kind="code", tokens=128, eager_s=4.0, compiled_s=2.0, spec_s=1.0, drafted=70, accepted=40),
        dict(prompt="chat-0", kind="chat", tokens=128, eager_s=4.0, compiled_s=2.0, spec_s=1.0, drafted=70, accepted=35),
    ]
    incomplete = [full[0]]
    _write_repeat_folder(folder, [full, incomplete])
    with pytest.raises(ValueError, match="Prompt mismatch"):
        report_repeat.summarize(folder)


def test_report_repeat_cli_and_no_torch_import(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "repeat-int4-g32-20261226T000000Z-deadbeef"
    entries = [
        dict(prompt="code-0", kind="code", tokens=128, eager_s=4.0, compiled_s=2.0, spec_s=1.0, drafted=70, accepted=42),
        dict(prompt="chat-0", kind="chat", tokens=128, eager_s=4.0, compiled_s=2.0, spec_s=1.0, drafted=70, accepted=35),
    ]
    _write_repeat_folder(folder, [entries, entries], precision="int4-g32")

    monkeypatch.setattr(sys, "argv", ["report_repeat.py", str(folder)])
    report_repeat.main()

    summary_path = folder / "summary.json"
    assert summary_path.is_file()
    saved = json.loads(summary_path.read_text())
    assert saved["precision"] == "int4-g32"
    assert saved["n_repeats"] == 2
    out = capsys.readouterr().out
    assert "precision=int4-g32" in out
    assert "dspark_k7" in out

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, report_repeat; assert 'torch' not in sys.modules"],
        check=False,
        cwd="bench",
    )
    assert proc.returncode == 0


def test_modal_repeat_helpers():
    assert modal_repeat._config_order(0, 7) == [
        ("hf", "plain", 0),
        ("hf-compiled", "plain", 0),
        ("hf-compiled", "spec", 7),
    ]
    assert modal_repeat._config_order(1, 7) == [
        ("hf-compiled", "plain", 0),
        ("hf-compiled", "spec", 7),
        ("hf", "plain", 0),
    ]
    assert modal_repeat._config_order(2, 7) == [
        ("hf-compiled", "spec", 7),
        ("hf", "plain", 0),
        ("hf-compiled", "plain", 0),
    ]

    for precision in ("bf16", "int4-g32", "int4-g32-hqq"):
        modal_repeat._validate_args(precision, 3, 7)
    with pytest.raises(ValueError, match="precision"):
        modal_repeat._validate_args("fp8", 3, 7)
    with pytest.raises(ValueError, match="repeats"):
        modal_repeat._validate_args("bf16", 0, 7)
    with pytest.raises(ValueError, match="k"):
        modal_repeat._validate_args("bf16", 3, 8)

    prompts48 = modal_repeat._load_prompts48(24, modal_repeat.ROOT / "bench" / "prompts48.json")
    assert len(prompts48) == 48
    assert sum(kind == "code" for _, kind, _ in prompts48) == 24
    assert sum(kind == "chat" for _, kind, _ in prompts48) == 24

    encoded_48 = [(p, k, [1] * 40) for p, k, _ in prompts48]
    modal_dflash._check_prompts(encoded_48, False, 128, 8, expected=48)
    with pytest.raises(ValueError, match="Unexpected prompt count"):
        modal_dflash._check_prompts(encoded_48, False, 128, 8)
    too_long = [("code-0", "code", [1] * 400), ("chat-0", "chat", [1] * 40)]
    with pytest.raises(ValueError, match="exceed max_len=512"):
        modal_dflash._check_prompts(too_long, True, 128, 8, expected=2)


@pytest.mark.parametrize("change,reason", [
    ({"tokens": 12800}, "token count"),
    ({"token_ids": [1]}, "token count"),
    ({"token_ids": [2]*128}, "differ from worker"),
    ({"temperature": 0.5}, "configuration"),
    ({"backend": "hf"}, "configuration"),
    ({"k": 3}, "configuration"),
    ({"target": "other"}, "configuration"),
    ({"seed": 2}, "Prompt or token"),
    ({"accepted": 71}, "acceptance"),
    ({"decode_seconds": -1}, "timing"),
    ({"decode_tokens_per_second": 300}, "timing"),
])
def test_corrupt_second_row(tmp_path, change, reason):
    entries = [dict(prompt=f"code-{i}", kind="code", tokens=128, eager_s=4., compiled_s=2.,
                    spec_s=1., drafted=70, accepted=35) for i in range(2)]
    _write_repeat_folder(tmp_path, [entries])
    path, = (tmp_path / "r0").glob("*-spec-*.json")
    rows = json.loads(path.read_text())
    rows[1].update(change)
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match=reason):
        report_repeat.summarize(tmp_path)


def test_incomplete_or_changed_run(tmp_path):
    entries = [dict(prompt="code-0", kind="code", tokens=128, eager_s=4., compiled_s=2.,
                    spec_s=1., drafted=70, accepted=35)]
    _write_repeat_folder(tmp_path, [entries, entries])
    path = tmp_path / "manifest.json"
    original = path.read_text()
    path.write_text(original.replace("a"*40, "f"*40))
    with pytest.raises(ValueError, match="Manifest"):
        report_repeat.summarize(tmp_path)
    path.write_text(original)
    (tmp_path / "r1").rename(tmp_path / "incomplete")
    with pytest.raises(ValueError, match="configuration"):
        report_repeat.summarize(tmp_path)


@pytest.mark.parametrize("precision,counts", [("bf16", [23, 20, 21]), ("int4-g32", [22]*3)])
def test_historical_replay(precision, counts):
    root = modal_repeat.ROOT / "results"
    previous = json.loads((root / f"repeat_{precision}_summary.json").read_text())
    replay = report_repeat.summarize(root / previous["run"])
    assert replay.pop("evidence")["status"] == "historical_only"
    differences = replay.pop("dspark_outputs_differing_from")
    assert differences["compiled_plain"] == counts
    assert differences["first_spec_repeat"] == [0]*3
    assert replay == previous


def test_worker_source_mismatch(tmp_path):
    path = tmp_path / "modal_repeat.py"
    path.write_bytes(b"source")
    source = {"files": {"bench/modal_repeat.py": evidence.digest(b"source")}}
    evidence.check_worker(source, path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Worker source"):
        evidence.check_worker(source, path)
