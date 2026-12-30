import json
import sys

import pytest

import report_profile_gap
from report_profile_gap import STEP_MARK, analyse, step_ms, summarize, time_steps


def _event(name, start, ms, cat="kernel", link=None):
    args = {} if link is None else {"External id": link}
    return dict(ph="X", cat=cat, name=name, ts=start * 1000, dur=ms * 1000, args=args)


def _events():
    # 0-4 and 2-6 overlap, 3-5 lies inside them, 6-10 is idle, 10-14 is busy again.
    return [
        dict(ph="M", name="process_name", pid=1),
        _event("cudaLaunchKernel", 0, 50, "cuda_runtime"),
        _event("Memcpy DtoH", 12, 2, "gpu_memcpy"),
        _event("ampere_gemm", 0, 4),
        _event("aten_scaled_dot_product", 2, 4),
        _event("softmax_copy", 3, 2),
        _event("Memset (Device)", 10, 2, "gpu_memset"),
        _event("rms_norm" + "x" * 200, 10, 2),
    ]


def test_analyse_by_hand():
    result = analyse(_events(), 2)
    assert (result["span_ms"], result["busy_ms"], result["idle_ms"]) == (7, 5, 2)
    assert result["kernels"] == 3
    assert result["groups"] == dict(matmul=2, attention=2, softmax=1, copy=2, other=1)
    assert result["top"][0] == dict(name="ampere_gemm", ms=2, calls=0.5)
    assert max(len(kernel["name"]) for kernel in result["top"]) == 160
    assert "ops" not in result and "warning" not in result


def test_ops_follow_external_id():
    events = [_event("aten::mm", 0, 1, "cpu_op", 7), _event("gemm", 1, 2, link=7),
              _event("gemm", 3, 2, link=7), _event("other", 5, 4, link=9)]
    result = analyse(events, 2)
    assert result["ops"] == {"aten::mm": 2}
    assert result["top"][0] == dict(name="gemm", ms=2, calls=1)
    assert "ops" not in analyse([_event("aten::mm", 0, 1, "cpu_op", 1), *events[3:]], 1)


def test_wrong_step_count_is_reported():
    marks = [_event(STEP_MARK, 0, 1, "user_annotation"),
             _event(STEP_MARK, 0, 1, "gpu_user_annotation"),
             _event("execute_context_0(0)_generation_4(4)", 10, 1, "user_annotation")]
    assert "warning" not in analyse(_events() + marks, 2)
    assert analyse(_events() + marks, 3)["warning"] == "trace holds 2 steps, expected 3"


def test_step_ms_by_hand():
    # Medians 2.0 and 2.64 seconds: 0.64 s over 64 steps.
    assert step_ms([9.0, 2.0, 1.0], [2.64, 2.0, 5.0]) == pytest.approx(10)
    seen = []
    timed = time_steps(lambda count: seen.append(count) or 1 + count / 100)
    assert seen == [64, 64, 128, 64, 128, 64, 128]
    assert timed["step_ms"] == pytest.approx(10)


@pytest.mark.parametrize("missing", [None, "ours-eager", "vllm"])
def test_report(tmp_path, monkeypatch, capsys, missing):
    folder = tmp_path / "run"
    folder.mkdir()
    for name in ("vllm", "ours-compiled", "ours-eager"):
        if name != missing:
            (folder / f"{name}.json").write_text(json.dumps(dict(
                step_ms=8.0, profile=analyse(_events(), 2))))
    monkeypatch.setattr(report_profile_gap, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["report_profile_gap.py", str(folder)])
    report_profile_gap.main()
    summary = json.loads((tmp_path / "profile_gap_summary.json").read_text())
    assert summary == summarize(folder)
    assert [name for name, part in summary.items() if part is None] == ([missing] if missing else [])
    printed = capsys.readouterr().out
    assert "ampere_gemm" in printed and "7.000" in printed
    assert (f"{missing}: missing" in printed) == bool(missing)


def test_main_can_skip_vllm(monkeypatch):
    import modal_profile_gap

    seen = []
    monkeypatch.setattr(modal_profile_gap, "_folder", lambda name: ("run", "local"))
    monkeypatch.setattr(modal_profile_gap.prepare, "remote", lambda: [])
    monkeypatch.setattr(modal_profile_gap, "_collect", lambda *args: None)
    monkeypatch.setattr(modal_profile_gap.profile_gap, "remote",
                        lambda *args: seen.append(args))
    modal_profile_gap.main(vllm=False)
    assert seen == [("run", [], 128, False)]
