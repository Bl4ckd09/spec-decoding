import json
import subprocess
import sys

import pytest

import code_tasks
import report_code_quality


def test_extract_code_two_blocks_takes_last_defining_entry_point():
    text = (
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a - b\n"
        "```\n"
    )
    code = code_tasks.extract_code(text, "add")
    assert "return a - b" in code
    assert "return a + b" not in code


def test_extract_code_ignores_example_usage_block_after_solution():
    text = (
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n"
        "Example:\n"
        "```python\n"
        "print(add(1, 2))\n"
        "```\n"
    )
    code = code_tasks.extract_code(text, "add")
    assert "return a + b" in code
    assert "print(add(1, 2))" not in code


def test_extract_code_no_fence_returns_whole_text():
    text = "def add(a, b):\n    return a + b\n"
    assert code_tasks.extract_code(text, "add") == text


def test_extract_code_unclosed_last_fence_runs_to_end():
    text = "intro\n```python\ndef add(a, b):\n    return a + b\n"
    code = code_tasks.extract_code(text, "add")
    assert code.startswith("def add(a, b):")
    assert "return a + b" in code


def test_run_program_pass():
    status, _ = code_tasks.run_program("assert 1 + 1 == 2\n")
    assert status == "passed"


def test_run_program_failed_assert():
    status, err = code_tasks.run_program("assert 1 + 1 == 3\n")
    assert status == "failed"
    assert "AssertionError" in err


def test_run_program_early_exit_does_not_pass():
    status, _ = code_tasks.run_program("import sys\nsys.exit(0)\n")
    assert status == "failed"


def test_run_program_timeout():
    status, _ = code_tasks.run_program("while True:\n    pass\n", timeout=1)
    assert status == "timeout"


def test_run_program_huge_stdout():
    status, _ = code_tasks.run_program("print('x' * 2_000_000)\nassert True\n")
    assert status == "passed"


def test_preamble_helpers_kept():
    task = {
        "preamble": "def helper():\n    return 41\n",
        "tests": "assert add_one() == 42\n",
    }
    program = code_tasks.build_program(task, "def add_one():\n    return helper() + 1\n")
    assert "def helper():" in program
    status, err = code_tasks.run_program(program)
    assert status == "passed", err


def _row(index, dataset, precision, *, truncated=False):
    return {
        "index": index,
        "dataset": dataset,
        "task_id": f"{dataset}-{index}",
        "entry_point": "f",
        "correct": None,
        "generated_tokens": 10,
        "truncated": truncated,
        "generation_pass": 1,
        "text": "ok",
        "precision": precision,
    }


def _write_code_run(folder, bf16_rows, int4_rows, exec_rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "bf16-Qwen3-8B-code-k0-t0.0.json").write_text(json.dumps(bf16_rows))
    (folder / "int4-g32-Qwen3-8B-code-k0-t0.0.json").write_text(json.dumps(int4_rows))
    (folder / "exec.json").write_text(json.dumps(exec_rows))


def test_report_numbers_tiny_handmade_case(tmp_path):
    folder = tmp_path / "code-test"
    specs = [
        (0, "humaneval", "passed", "passed", False, False),
        (1, "humaneval", "failed", "passed", False, False),
        (2, "mbpp", "passed", "failed", True, False),
        (3, "mbpp", "passed", "timeout", False, True),
    ]
    bf16_rows = []
    int4_rows = []
    exec_rows = []
    for index, dataset, bf_status, q_status, bf_trunc, q_trunc in specs:
        bf16_rows.append(_row(index, dataset, "bf16", truncated=bf_trunc))
        int4_rows.append(_row(index, dataset, "int4-g32", truncated=q_trunc))
        exec_rows.append({"precision": "bf16", "index": index, "status": bf_status, "error": ""})
        exec_rows.append({"precision": "int4-g32", "index": index, "status": q_status, "error": ""})
    _write_code_run(folder, bf16_rows, int4_rows, exec_rows)

    summary = report_code_quality.summarize(folder)
    all_split = summary["splits"]["all"]
    assert all_split["n_questions"] == 4
    assert all_split["precisions"]["bf16"]["passed"] == 3
    assert all_split["precisions"]["bf16"]["accuracy"] == pytest.approx(0.75)
    assert all_split["precisions"]["bf16"]["truncated"] == 1
    assert all_split["precisions"]["bf16"]["timeouts"] == 0
    assert all_split["precisions"]["int4-g32"]["passed"] == 2
    assert all_split["precisions"]["int4-g32"]["accuracy"] == pytest.approx(0.5)
    assert all_split["precisions"]["int4-g32"]["truncated"] == 1
    assert all_split["precisions"]["int4-g32"]["timeouts"] == 1
    paired = all_split["paired"]
    assert paired["both_right"] == 1
    assert paired["only_bf16_right"] == 2
    assert paired["only_4bit_right"] == 1
    assert paired["both_wrong"] == 0
    assert paired["diff_points"] == pytest.approx(-25.0)
    lo, hi = paired["diff_ci95_points"]
    assert lo <= paired["diff_points"] <= hi
    # only_bf16=2, only_4bit=1 -> n=3, k=1; 2*(C(3,0)+C(3,1))/8 = 1.0
    assert paired["mcnemar_exact_p"] == pytest.approx(1.0)

    he = summary["splits"]["humaneval"]
    assert he["precisions"]["bf16"]["passed"] == 1
    assert he["precisions"]["int4-g32"]["passed"] == 2
    assert he["paired"]["diff_points"] == pytest.approx(50.0)
    assert he["paired"]["mcnemar_exact_p"] == pytest.approx(1.0)

    mb = summary["splits"]["mbpp"]
    assert mb["precisions"]["bf16"]["passed"] == 2
    assert mb["precisions"]["int4-g32"]["passed"] == 0
    assert mb["precisions"]["int4-g32"]["timeouts"] == 1
    assert mb["paired"]["diff_points"] == pytest.approx(-100.0)
    # only_bf16=2, only_4bit=0 -> 2 * 1 / 4 = 0.5
    assert mb["paired"]["mcnemar_exact_p"] == pytest.approx(0.5)


def test_missing_exec_rows_raise(tmp_path):
    folder = tmp_path / "code-missing"
    bf16_rows = [_row(0, "humaneval", "bf16"), _row(1, "mbpp", "bf16")]
    int4_rows = [_row(0, "humaneval", "int4-g32"), _row(1, "mbpp", "int4-g32")]
    exec_rows = [
        {"precision": "bf16", "index": 0, "status": "passed", "error": ""},
        {"precision": "int4-g32", "index": 0, "status": "passed", "error": ""},
        {"precision": "bf16", "index": 1, "status": "passed", "error": ""},
    ]
    _write_code_run(folder, bf16_rows, int4_rows, exec_rows)
    with pytest.raises(ValueError, match="Missing exec result"):
        report_code_quality.summarize(folder)


def test_question_sets_differ_raise(tmp_path):
    folder = tmp_path / "code-mismatch"
    bf16_rows = [_row(0, "humaneval", "bf16"), _row(1, "mbpp", "bf16")]
    int4_rows = [_row(0, "humaneval", "int4-g32"), _row(2, "mbpp", "int4-g32")]
    exec_rows = [
        {"precision": "bf16", "index": 0, "status": "passed", "error": ""},
        {"precision": "bf16", "index": 1, "status": "passed", "error": ""},
        {"precision": "int4-g32", "index": 0, "status": "passed", "error": ""},
        {"precision": "int4-g32", "index": 2, "status": "passed", "error": ""},
    ]
    _write_code_run(folder, bf16_rows, int4_rows, exec_rows)
    with pytest.raises(ValueError, match="Question sets differ"):
        report_code_quality.summarize(folder)


def test_report_code_quality_has_no_torch_import():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, report_code_quality; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd="bench",
    )
    assert result.returncode == 0, result.stderr
