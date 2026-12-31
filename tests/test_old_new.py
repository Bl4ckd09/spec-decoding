import json
import sys
from pathlib import Path

import pytest

import modal_old_new
from report_old_new import summarize


def _run(k, seconds, tokens):
    return dict(kind="plain" if k is None else "spec", k=k, outputs=tokens,
                stats=dict(prompts=[dict(tokens=len(row)) for row in tokens],
                           total_seconds=seconds, row_rounds=sum(len(row) for row in tokens) - len(tokens)))


def _record(seconds, tokens, gpu="NVIDIA H100"):
    plain = [[1] * 50, [2] * 50]
    spec = tokens
    n_differ = sum(left != right for left, right in zip(plain, spec))
    old = seconds == 2.0
    return dict(batch=2, requests=2, gpu_name=gpu, step_ms=dict(plain=10.0 if old else 5.0,
                check={"3": 12.0 if old else 6.0}, draft={"3": 8.0 if old else 4.0}),
                runs=[_run(None, seconds, plain), _run(3, seconds / 2, spec),
                      _run(3, seconds / 2, spec), _run(None, seconds, plain)],
                compare={"3": dict(spec_runs_equal=True, n_differ=n_differ,
                                   max_logit_gap=0.5 if n_differ else None)})


def _write_run(folder, old_tokens, new_tokens):
    for index, version, tokens, seconds in (
            (1, "old", old_tokens, 2.0), (2, "new", new_tokens, 1.0),
            (3, "new", new_tokens, 1.0), (4, "old", old_tokens, 2.0)):
        child = folder / f"{index}-{version}"
        child.mkdir()
        (child / "g2.json").write_text(json.dumps(_record(seconds, tokens)))


def test_report_ratio(tmp_path):
    old = [[1] * 50, [2] * 50]
    new = [[1] * 50, [3] * 50]
    _write_run(tmp_path, old, new)
    plain, three = summarize(tmp_path)
    assert plain["k"] is None and three["k"] == 3
    assert plain["old"] == dict(mean=50.0, min=50.0, max=50.0)
    assert plain["new"] == dict(mean=100.0, min=100.0, max=100.0)
    assert plain["ratio"] == pytest.approx(2.0)
    assert three["ratio"] == pytest.approx(2.0)
    assert plain["n_differ"] == 0
    assert three["n_differ"] == 1
    assert three["old_plain_ms"] == 10.0 and three["new_plain_ms"] == 5.0
    assert three["old_check_ms"] == 12.0 and three["new_draft_ms"] == 4.0


def test_missing_child_fails(tmp_path):
    _write_run(tmp_path, [[1] * 50, [2] * 50], [[1] * 50, [2] * 50])
    for path in (tmp_path / "3-new").iterdir():
        path.unlink()
    (tmp_path / "3-new").rmdir()
    with pytest.raises(ValueError, match="Missing child 3-new"):
        summarize(tmp_path)


def test_equal_refs_fail():
    with pytest.raises(ValueError, match="same commit"):
        modal_old_new._resolve_refs("HEAD", "HEAD")


def test_child_path_loads_chosen_tree(tmp_path):
    trees = {}
    stub = (
        "from pathlib import Path\nimport batch\n"
        "class guesses:\n"
        "    local = staticmethod(lambda run_id, *args: Path(run_id).write_text("
        "batch.WHERE + '\\n' + batch.__file__))\n"
    )
    for name in ("old", "new", "cwd"):
        folder = tmp_path / name
        bench = folder / "bench"
        bench.mkdir(parents=True)
        (folder / "batch.py").write_text(f"WHERE = {name!r}\n")
        for module in ("dflash.py", "dspark.py", "grouped.py"):
            (folder / module).write_text("")
        (bench / "modal_batch.py").write_text("")
        (bench / "modal_probe_attention.py").write_text(stub)
        trees[name] = folder
    out = tmp_path / "loaded.txt"
    prompts = tmp_path / "prompts.json"
    prompts.write_text("[]")
    saved = sys.path[:]
    sys.path[:0] = [str(trees["new"]), str(trees["new"] / "bench"),
                    str(trees["cwd"]), str(trees["cwd"] / "bench"), ""]
    try:
        modal_old_new._run_child(trees["old"], str(out), prompts, 1, 1, [3])
    finally:
        sys.path[:] = saved
    where, path = out.read_text().splitlines()
    assert where == "old"
    assert Path(path).resolve().is_relative_to(trees["old"].resolve())
