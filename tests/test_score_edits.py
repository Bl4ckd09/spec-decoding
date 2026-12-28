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


def test_answer_id_mismatch_raises(tmp_path):
    lookup = tmp_path / "lookup-a"
    _write_lookup(lookup, ["10", "11"], {kind: ["a", "b"] for kind in modal_score_edits.KINDS})
    answers = tmp_path / "edit-models-x"
    answers.mkdir()
    (answers / "Qwen2.5-Coder-32B-Instruct.json").write_text(json.dumps(dict(
        problems=[dict(id="10", text="x = 1", truncated=False),
                  dict(id="12", text="x = 2", truncated=False)],
    )))
    with pytest.raises(ValueError, match="Problem ids mismatch"):
        modal_score_edits.collect_jobs(
            [str(lookup)], decode=lambda text: text, answers_folder=str(answers),
        )


def test_report_model_numbers_by_hand(tmp_path):
    folder = tmp_path / "edits-score-models"
    folder.mkdir()
    # plain: 1 pass, 2 pass, 3 fail, 4 pass
    # model: 1 fail, 2 pass, 3 pass, 4 fail; truncated on 3 and 4
    specs = [
        ("1", True, False, False),
        ("2", True, True, False),
        ("3", False, True, True),
        ("4", True, False, True),
    ]
    problems = []
    for pid, plain, model, truncated in specs:
        def cell(ok):
            return dict(status="passed" if ok else "failed", error="", code_hash="h")

        problems.append(dict(
            id=pid,
            reference_failed=False,
            reference=dict(status="passed", error=""),
            before=dict(status="failed", error=""),
            runs={"lookup-l4": {kind: cell(plain if kind == "plain" else False)
                                for kind in modal_score_edits.KINDS}},
            models={"Qwen2.5-Coder-32B-Instruct": dict(
                status="passed" if model else "failed",
                error="",
                code_hash="m",
                truncated=truncated,
            )},
        ))
    (folder / "scores.json").write_text(json.dumps(dict(
        folders=["lookup-l4"],
        models=["Qwen2.5-Coder-32B-Instruct"],
        problems=problems,
    )))
    summary = report_score_edits.summarize(folder)
    stats = summary["models"]["Qwen2.5-Coder-32B-Instruct"]
    assert stats["passed"] == 2
    assert stats["n"] == 4
    assert stats["truncated"] == 2
    # Wilson 95% for 2/4: z=1.959963984540054
    z = 1.959963984540054
    n, p = 4, 0.5
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * ((p * (1.0 - p) + z * z / (4.0 * n)) / n) ** 0.5 / denom
    assert stats["wilson_ci95"][0] == pytest.approx(center - half)
    assert stats["wilson_ci95"][1] == pytest.approx(center + half)
    vs = stats["vs_plain"]
    assert vs["only_model"] == ["3"]
    assert vs["only_plain"] == ["1", "4"]
    # b=1, c=2, n=3, k=1: 2 * (C(3,0)+C(3,1)) / 8 = 8/8 = 1.0
    assert vs["mcnemar_exact_p"] == pytest.approx(1.0)


def _write_answers(folder, by_name):
    folder.mkdir()
    for name, rows in by_name.items():
        (folder / f"{name}.json").write_text(json.dumps(dict(
            problems=[dict(id=pid, text=text, truncated=False) for pid, text in rows])))
    return folder


def test_score_answers_without_folders(tmp_path):
    ids = list(modal_score_edits.load_problems()[1])[:3]
    plain = [(pid, f"x = {i}") for i, pid in enumerate(ids)]
    copy1 = [*plain[:2], (ids[2], "x = 9")]
    folder = _write_answers(tmp_path / "answers", dict(plain=plain, copy1=copy1))
    got, jobs, answers, models = modal_score_edits.collect_jobs([], None, folder)
    assert got == ids and answers == {}
    assert {key[0] for key, _ in jobs} == {"reference", "before", "model"}
    programs, mapping = modal_score_edits.share_programs(jobs)
    results = {digest: ("passed", "") for digest, _ in programs}
    results[mapping[("model", "copy1", ids[2])]] = ("failed", "")
    scores = modal_score_edits.assemble_scores(got, [], answers, mapping, results, models)
    (tmp_path / "scores.json").write_text(json.dumps(scores))
    summary = report_score_edits.summarize(tmp_path)
    assert summary["models"]["plain"]["passed"] == 3
    assert "vs_plain" not in summary["models"]["plain"]
    assert summary["models"]["copy1"]["passed"] == 2
    vs = summary["models"]["copy1"]["vs_plain"]
    assert (vs["only_model"], vs["only_plain"], vs["same_code"]) == ([], [ids[2]], 2)
    assert vs["mcnemar_exact_p"] == 1.0
    report_score_edits._show(summary)


def test_score_answers_id_mismatch_and_no_input(tmp_path, monkeypatch):
    ids = list(modal_score_edits.load_problems()[1])[:2]
    folder = _write_answers(tmp_path / "answers", dict(a=[(ids[0], "x")], b=[(ids[1], "x")]))
    with pytest.raises(ValueError, match="mismatch"):
        modal_score_edits.collect_jobs([], None, folder)
    with pytest.raises(ValueError, match="answers or both"):
        modal_score_edits.main("", "")
