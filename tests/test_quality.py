import json
import subprocess
import sys
from decimal import Decimal

import pytest

import modal_quality
import report_quality


def test_extract_answer_cases():
    assert report_quality.extract_answer(r"The answer is \boxed{1,234}.") == Decimal("1234")
    assert report_quality.extract_answer(r"Total cost: \boxed{\$18.00}") == Decimal("18")
    assert report_quality.extract_answer(r"Total cost: \boxed{\\$18.00}") == Decimal("18")
    assert report_quality.extract_answer(r"Ratio: \boxed{\frac{1}{2}}") == Decimal("0.5")
    assert report_quality.extract_answer(r"Ratio: \boxed{3/4}") == Decimal("0.75")
    assert report_quality.extract_answer(r"\boxed{42 \text{ dollars}}") == Decimal("42")
    assert report_quality.extract_answer(r"\boxed{\text{The answer is } \text{99}}") == Decimal("99")
    assert report_quality.extract_answer(r"\boxed{12\!\%}") == Decimal("12")
    assert report_quality.extract_answer(r"First \boxed{10}, corrected to \boxed{25}.") == Decimal("25")
    assert report_quality.extract_answer("First 10, then 20, so the final answer is 35.") == Decimal("35")
    assert report_quality.extract_answer(r"Change is \boxed{-7.5}") == Decimal("-7.5")
    assert report_quality.extract_answer("Temperature dropped to -12 degrees.") == Decimal("-12")
    assert report_quality.extract_answer("No numeric answer at all.") is None
    assert report_quality.extract_answer(r"\boxed{\text{unknown}}") is None


def test_extract_gold():
    assert report_quality.extract_gold("Step 1... Step 2...\n#### 1,234") == Decimal("1234")
    assert report_quality.extract_gold("#### -18.5") == Decimal("-18.5")
    with pytest.raises(ValueError):
        report_quality.extract_gold("no separator here 42")


def test_mcnemar_exact_pvalue_hand_computed():
    # b=1, c=9 -> n=10, k=1
    # P = 2 * (C(10,0) + C(10,1)) / 2^10 = 2 * (1 + 10) / 1024 = 22 / 1024
    assert report_quality.mcnemar_exact_pvalue(1, 9) == pytest.approx(22 / 1024)
    assert report_quality.mcnemar_exact_pvalue(9, 1) == pytest.approx(22 / 1024)

    # b=2, c=3 -> n=5, k=2
    # P = 2 * (1 + 5 + 10) / 32 = 32 / 32 = 1.0
    assert report_quality.mcnemar_exact_pvalue(2, 3) == pytest.approx(1.0)

    # b=0, c=0 -> 1.0
    assert report_quality.mcnemar_exact_pvalue(0, 0) == pytest.approx(1.0)

    # b=0, c=6 -> 2 * 1 / 64 = 1/32
    assert report_quality.mcnemar_exact_pvalue(0, 6) == pytest.approx(1 / 32)


def _write_run(folder, bf16_rows, int4_rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "bf16-Qwen3-8B-gsm8k-k0-t0.0.json").write_text(json.dumps(bf16_rows))
    (folder / "int4-g32-Qwen3-8B-gsm8k-k0-t0.0.json").write_text(json.dumps(int4_rows))


def _make_row(idx, gold, text, precision, *, truncated=False, tokens=50):
    return {
        "index": idx,
        "gold": str(gold),
        "prediction": None,
        "correct": False,
        "generated_tokens": tokens,
        "truncated": truncated,
        "text": text,
        "precision": precision,
    }


def test_paired_interval_contains_point_value_and_rescores(tmp_path):
    folder = tmp_path / "quality-test"
    bf16_rows = []
    int4_rows = []
    # 20 questions: 12 both right, 4 only bf16 right, 2 only int4 right, 2 both wrong
    for i in range(20):
        gold = 100 + i
        if i < 12:
            b_txt = rf"Solution: \boxed{{{gold}}}"
            q_txt = rf"Solution: \boxed{{\${gold}.00}}"
        elif i < 16:
            b_txt = rf"Solution: \boxed{{{gold}}}"
            q_txt = r"Solution: \boxed{9999}"
        elif i < 18:
            b_txt = "No answer parsed"
            q_txt = rf"Solution: \boxed{{{gold}}}"
        else:
            b_txt = r"Wrong \boxed{0}"
            q_txt = r"Wrong \boxed{0}"
        bf16_rows.append(_make_row(i, gold, b_txt, "bf16", truncated=(i == 19), tokens=40))
        int4_rows.append(_make_row(i, gold, q_txt, "int4-g32", truncated=(i >= 18), tokens=60))

    _write_run(folder, bf16_rows, int4_rows)
    summary = report_quality.summarize(folder)

    assert summary["n_questions"] == 20
    bf = summary["precisions"]["bf16"]
    q4 = summary["precisions"]["int4-g32"]
    assert bf["correct"] == 16
    assert bf["accuracy"] == pytest.approx(0.8)
    assert bf["unparsed"] == 2
    assert bf["truncated"] == 1
    assert bf["mean_tokens"] == pytest.approx(40.0)
    assert bf["wilson_ci95"][0] < bf["accuracy"] < bf["wilson_ci95"][1]

    assert q4["correct"] == 14
    assert q4["accuracy"] == pytest.approx(0.7)
    assert q4["unparsed"] == 0
    assert q4["truncated"] == 2
    assert q4["mean_tokens"] == pytest.approx(60.0)

    paired = summary["paired"]
    assert paired["both_right"] == 12
    assert paired["only_bf16_right"] == 4
    assert paired["only_4bit_right"] == 2
    assert paired["both_wrong"] == 2
    assert paired["diff_points"] == pytest.approx(-10.0)
    lo, hi = paired["diff_ci95_points"]
    assert lo <= paired["diff_points"] <= hi
    # Exact McNemar for b=4, c=2 -> n=6, k=2: 2 * (1 + 6 + 15) / 64 = 44 / 64
    assert paired["mcnemar_exact_p"] == pytest.approx(44 / 64)


def test_mismatched_question_sets_raise(tmp_path):
    folder = tmp_path / "quality-mismatch"
    bf16_rows = [
        _make_row(0, 10, r"\boxed{10}", "bf16"),
        _make_row(1, 20, r"\boxed{20}", "bf16"),
    ]
    int4_rows = [
        _make_row(0, 10, r"\boxed{10}", "int4-g32"),
        _make_row(2, 30, r"\boxed{30}", "int4-g32"),
    ]
    _write_run(folder, bf16_rows, int4_rows)
    with pytest.raises(ValueError, match="Question sets differ"):
        report_quality.summarize(folder)


def test_report_quality_has_no_torch_import():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, report_quality; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd="bench",
    )
    assert result.returncode == 0, result.stderr


def test_modal_quality_config():
    assert modal_quality.app.name == "spec-decoding-quality"
    assert modal_quality.PASSES == ((32, 512), (16, 1536))
    assert modal_quality.quality_gpu_options["timeout"] == 4500
    assert modal_quality.quality_gpu_options["retries"] == 0
    assert modal_quality.quality_gpu_options["max_containers"] == 2
    assert modal_quality._parse_precisions("bf16,int4-g32") == ["bf16", "int4-g32"]


def test_prepare_greedy_matches_argmax_despite_sampling_config():
    import torch
    from parity_dspark import tiny_models

    model, _ = tiny_models()
    model.generation_config.do_sample = True
    model.generation_config.temperature = 0.6
    model.generation_config.top_k = 20
    model.generation_config.top_p = 0.95
    model.generation_config.transformers_version = "4.51.0"
    model.generation_config.eos_token_id = None

    max_new_tokens = 8
    kwargs, effective = modal_quality._prepare_greedy(model, max_new_tokens)
    assert effective.do_sample is False
    assert effective.num_beams == 1
    assert effective.repetition_penalty == 1.0
    assert effective.temperature is None
    assert effective.top_p is None
    assert effective.top_k is None

    prompt = torch.tensor([[1, 2, 3, 4]])
    torch.manual_seed(1)
    first = model.generate(prompt, **kwargs)
    torch.manual_seed(2)
    second = model.generate(prompt, **kwargs)
    assert first.tolist() == second.tolist()

    ids = prompt
    greedy = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            nxt = model(ids).logits[:, -1].argmax(dim=-1, keepdim=True)
            greedy.append(int(nxt.item()))
            ids = torch.cat([ids, nxt], dim=-1)
    assert first[0, prompt.shape[1]:].tolist() == greedy
