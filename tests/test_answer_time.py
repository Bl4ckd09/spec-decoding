import json
import subprocess
import sys

import pytest

import modal_answer_time
import report_answer_time


def _tasks():
    tasks = []
    for i in range(164):
        tasks.append(dict(index=i, dataset="humaneval"))
    for i in range(427):
        tasks.append(dict(index=164 + i, dataset="mbpp"))
    return tasks


def test_select_tasks_fixed_proportion_unique():
    tasks = _tasks()
    first = modal_answer_time.select_tasks(tasks, 150)
    second = modal_answer_time.select_tasks(tasks, 150)
    assert first == second
    assert len(first) == 150
    assert sum(task["dataset"] == "humaneval" for task in first) == 42
    assert sum(task["dataset"] == "mbpp" for task in first) == 108
    indices = [task["index"] for task in first]
    assert indices == sorted(indices)
    assert len(set(indices)) == 150
    assert modal_answer_time.select_tasks(tasks, 591) == tasks
    assert modal_answer_time.select_tasks(tasks, 600) == tasks


def _row(index, dataset, precision, style, prefill, decode, tokens, truncated):
    return {
        "prompt": str(index),
        "kind": dataset,
        "dataset": dataset,
        "precision": precision,
        "style": style,
        "prefill_seconds": prefill,
        "decode_seconds": decode,
        "tokens": tokens,
        "truncated": truncated,
        "text": "ok",
    }


def _write_run(folder, cells, exec_rows):
    folder.mkdir(parents=True, exist_ok=True)
    for precision, styles in cells.items():
        dest = folder / precision
        dest.mkdir(parents=True, exist_ok=True)
        for style, rows in styles.items():
            path = dest / f"hf-compiled-dspark_qwen3_8b_block7-answers-{style}-k7-t0.0.json"
            path.write_text(json.dumps(rows))
    (folder / "exec.json").write_text(json.dumps(exec_rows))


def _tiny_case():
    specs = [
        (0, "humaneval", False, True, True),
        (1, "humaneval", False, False, True),
        (2, "mbpp", True, True, True),
        (3, "mbpp", False, True, False),
    ]
    # seconds = prefill + decode. 4-bit is half of bf16. code-only is double normal.
    timing = {
        ("bf16", "normal"): [(0.2, 0.8, 10), (0.4, 1.6, 20), (0.2, 0.8, 10), (0.4, 1.6, 20)],
        ("int4-g32", "normal"): [(0.1, 0.4, 12), (0.2, 0.8, 24), (0.1, 0.4, 12), (0.2, 0.8, 24)],
        ("bf16", "code-only"): [(0.4, 1.6, 8), (0.8, 3.2, 16), (0.4, 1.6, 8), (0.8, 3.2, 16)],
        ("int4-g32", "code-only"): [(0.2, 0.8, 9), (0.4, 1.6, 18), (0.2, 0.8, 9), (0.4, 1.6, 18)],
    }
    passed = {
        ("bf16", "normal"): [True, False, True, True],
        ("int4-g32", "normal"): [True, True, True, False],
        ("bf16", "code-only"): [True, True, False, True],
        ("int4-g32", "code-only"): [False, True, True, True],
    }
    truncated = {
        ("bf16", "normal"): [False, False, True, False],
        ("int4-g32", "normal"): [False, False, False, True],
        ("bf16", "code-only"): [False, True, False, False],
        ("int4-g32", "code-only"): [True, False, False, False],
    }
    cells = {precision: {} for precision in ("bf16", "int4-g32")}
    exec_rows = []
    for precision in ("bf16", "int4-g32"):
        for style in ("normal", "code-only"):
            rows = []
            for i, (index, dataset, *_rest) in enumerate(specs):
                prefill, decode, tokens = timing[(precision, style)][i]
                rows.append(_row(
                    index, dataset, precision, style, prefill, decode, tokens,
                    truncated[(precision, style)][i],
                ))
                exec_rows.append({
                    "precision": precision,
                    "style": style,
                    "index": index,
                    "status": "passed" if passed[(precision, style)][i] else "failed",
                    "error": "",
                })
            cells[precision][style] = rows
    return cells, exec_rows


def test_report_numbers_tiny_handmade_case(tmp_path):
    folder = tmp_path / "answers-test"
    cells, exec_rows = _tiny_case()
    _write_run(folder, cells, exec_rows)
    summary = report_answer_time.summarize(folder)

    bf16_n = summary["cells"]["bf16"]["normal"]
    assert bf16_n["mean_seconds"] == pytest.approx(1.5)
    assert bf16_n["median_seconds"] == pytest.approx(1.5)
    assert bf16_n["mean_tokens"] == pytest.approx(15.0)
    assert bf16_n["tokens_per_second"] == pytest.approx(60 / 4.8)
    assert bf16_n["passed"] == 3
    assert bf16_n["truncated"] == 1

    int4_n = summary["cells"]["int4-g32"]["normal"]
    assert int4_n["mean_seconds"] == pytest.approx(0.75)
    assert int4_n["median_seconds"] == pytest.approx(0.75)
    assert int4_n["mean_tokens"] == pytest.approx(18.0)
    assert int4_n["tokens_per_second"] == pytest.approx(72 / 2.4)
    assert int4_n["passed"] == 3
    assert int4_n["truncated"] == 1

    bf16_c = summary["cells"]["bf16"]["code-only"]
    assert bf16_c["mean_seconds"] == pytest.approx(3.0)
    assert bf16_c["passed"] == 3
    assert bf16_c["truncated"] == 1

    paired = summary["paired"]["int4_over_bf16"]["normal"]["all"]
    assert paired["ratio"] == pytest.approx(0.5)
    assert paired["ci95"] == pytest.approx([0.5, 0.5])
    assert paired["n_int4_sooner"] == 4

    he = summary["paired"]["int4_over_bf16"]["normal"]["humaneval"]
    assert he["ratio"] == pytest.approx(0.5)
    assert he["n_int4_sooner"] == 2
    mb = summary["paired"]["int4_over_bf16"]["code-only"]["mbpp"]
    assert mb["ratio"] == pytest.approx(0.5)
    assert mb["n"] == 2

    style_bf16 = summary["paired"]["code_only_over_normal"]["bf16"]
    assert style_bf16["ratio"] == pytest.approx(2.0)
    assert style_bf16["ci95"] == pytest.approx([2.0, 2.0])
    style_int4 = summary["paired"]["code_only_over_normal"]["int4-g32"]
    assert style_int4["ratio"] == pytest.approx(2.0)


def test_task_sets_differ_raise(tmp_path):
    folder = tmp_path / "answers-mismatch"
    cells, exec_rows = _tiny_case()
    cells["int4-g32"]["normal"][3]["prompt"] = "99"
    cells["int4-g32"]["normal"][3]["dataset"] = "mbpp"
    _write_run(folder, cells, exec_rows)
    with pytest.raises(ValueError, match="Task sets differ"):
        report_answer_time.summarize(folder)


def test_missing_exec_rows_raise(tmp_path):
    folder = tmp_path / "answers-missing"
    cells, exec_rows = _tiny_case()
    exec_rows = [row for row in exec_rows if not (
        row["precision"] == "int4-g32" and row["style"] == "code-only" and row["index"] == 3
    )]
    _write_run(folder, cells, exec_rows)
    with pytest.raises(ValueError, match="Missing exec result"):
        report_answer_time.summarize(folder)


def test_report_answer_time_cli_and_no_torch_import(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "answers-cli"
    cells, exec_rows = _tiny_case()
    _write_run(folder, cells, exec_rows)
    output = tmp_path / "out"
    monkeypatch.setattr(report_answer_time, "RESULTS", output)
    monkeypatch.setattr(sys, "argv", ["report_answer_time.py", str(folder)])
    report_answer_time.main()
    saved = json.loads((output / "answer_time_summary.json").read_text())
    assert saved["cells"]["bf16"]["normal"]["passed"] == 3
    assert "4-bit / bf16" in capsys.readouterr().out

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, report_answer_time; assert 'torch' not in sys.modules"],
        check=False,
        cwd="bench",
    )
    assert proc.returncode == 0
