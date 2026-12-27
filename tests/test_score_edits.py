import json
from pathlib import Path

import pytest

import code_tasks
import modal_score_edits
import report_score_edits


def test_build_program_joins_code_and_tests():
    program = modal_score_edits.build_program("x = 1", "assert x == 1")
    assert program == "x = 1\nassert x == 1"
    status, err = code_tasks.run_program(program)
    assert status == "passed", err


def test_extract_code_with_and_without_fence():
    fenced = (
        "intro\n"
        "```python\n"
        "def first():\n"
        "    return 1\n"
        "```\n"
        "```python\n"
        "def last():\n"
        "    return 2\n"
        "```\n"
    )
    assert "def last()" in modal_score_edits.extract_answer_code(fenced)
    assert "def first()" not in modal_score_edits.extract_answer_code(fenced)
    plain = "def add(a, b):\n    return a + b\n"
    assert modal_score_edits.extract_answer_code(plain) == plain


def test_share_equal_programs():
    items = [
        ("a", "print(1)\n"),
        ("b", "print(2)\n"),
        ("c", "print(1)\n"),
    ]
    unique, mapping = modal_score_edits.share_programs(items)
    assert len(unique) == 2
    assert mapping["a"] == mapping["c"]
    assert mapping["a"] != mapping["b"]


def _write_lookup(folder: Path, ids, outputs_by_kind):
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(
        prompts=[dict(id=pid, prompt_ids=[1]) for pid in ids],
        runs=[
            dict(kind="dspark", outputs=outputs_by_kind["dspark"]),
            dict(kind="copy", outputs=outputs_by_kind["copy"]),
            dict(kind="copy", outputs=outputs_by_kind["copy"]),
            dict(kind="dspark", outputs=outputs_by_kind["dspark"]),
            dict(kind="plain", outputs=outputs_by_kind["plain"]),
        ],
    )
    (folder / "edits.json").write_text(json.dumps(payload))


def test_problem_id_mismatch_raises(tmp_path):
    left = tmp_path / "lookup-a"
    right = tmp_path / "lookup-b"
    outs = {kind: ["x = 1"] for kind in modal_score_edits.KINDS}
    _write_lookup(left, ["10", "11"], {kind: ["a", "b"] for kind in modal_score_edits.KINDS})
    _write_lookup(right, ["10", "12"], {kind: ["a", "b"] for kind in modal_score_edits.KINDS})
    with pytest.raises(ValueError, match="Problem ids mismatch"):
        modal_score_edits.collect_jobs([str(left), str(right)], decode=lambda text: text)


def test_reference_failed_is_marked():
    ids = ["10"]
    folders = ["lookup-a"]
    answers = {"lookup-a": {kind: {"10": "x = 1"} for kind in modal_score_edits.KINDS}}
    jobs = [
        (("reference", "10"), "ref"),
        (("before", "10"), "before"),
        *[(( "lookup-a", kind, "10"), "ans") for kind in modal_score_edits.KINDS],
    ]
    unique, mapping = modal_score_edits.share_programs(jobs)
    results = {digest: ("passed", "") for digest, _ in unique}
    results[mapping[("reference", "10")]] = ("failed", "AssertionError\nline2\n")
    scores = modal_score_edits.assemble_scores(ids, folders, answers, mapping, results)
    row = scores["problems"][0]
    assert row["reference_failed"] is True
    assert row["reference"]["status"] == "failed"
    assert "AssertionError" in row["reference"]["error"]
    assert row["runs"]["lookup-a"]["plain"]["status"] == "passed"


def test_report_numbers_by_hand(tmp_path):
    folder = tmp_path / "edits-score-test"
    folder.mkdir()
    problems = []
    specs = [
        # id, ref_ok, plain, dspark, copy, hashes
        ("1", True, True, True, False, ("h1", "h1", "h2")),
        ("2", True, True, False, True, ("h3", "h4", "h3")),
        ("3", True, False, True, True, ("h5", "h6", "h6")),
        ("4", False, True, True, True, ("h7", "h7", "h7")),
    ]
    for pid, ref_ok, plain, dspark, copy, hashes in specs:
        def cell(ok, digest):
            return dict(status="passed" if ok else "failed", error="", code_hash=digest)

        problems.append(dict(
            id=pid,
            reference_failed=not ref_ok,
            reference=dict(status="passed" if ref_ok else "failed", error=""),
            before=dict(status="failed", error=""),
            runs={"lookup-l4": {
                "plain": cell(plain, hashes[0]),
                "dspark": cell(dspark, hashes[1]),
                "copy": cell(copy, hashes[2]),
            }},
        ))
    (folder / "scores.json").write_text(json.dumps(dict(folders=["lookup-l4"], problems=problems)))
    summary = report_score_edits.summarize(folder)
    kinds = summary["folders"]["lookup-l4"]["kinds"]
    assert kinds["plain"]["passed"] == 3
    assert kinds["plain"]["n"] == 4
    assert kinds["plain"]["passed_reference"] == 2
    assert kinds["plain"]["n_reference"] == 3
    assert kinds["dspark"]["passed"] == 3
    assert kinds["dspark"]["passed_reference"] == 2
    assert kinds["copy"]["passed"] == 3
    assert kinds["copy"]["passed_reference"] == 2
    dspark = summary["folders"]["lookup-l4"]["pairs"]["dspark_vs_plain"]
    assert dspark["only_left"] == ["3"]
    assert dspark["only_right"] == ["2"]
    assert dspark["same_code"] == 2
    copy = summary["folders"]["lookup-l4"]["pairs"]["copy_vs_plain"]
    assert copy["only_left"] == ["3"]
    assert copy["only_right"] == ["1"]
    assert copy["same_code"] == 2
