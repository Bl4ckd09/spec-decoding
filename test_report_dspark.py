import json
import sys

import report_dflash


def test_dspark_report_compares_drafts_against_shared_plain(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "dspark-smoke-example"
    folder.mkdir()

    def save(draft, variant, k, rows):
        (folder / f"hf-compiled-{draft}-{variant}-k{k}-t0.0.json").write_text(json.dumps(rows))

    def decoding(draft, variant, k, seconds, diverge=False):
        rows = []
        for kind in ("chat", "code"):
            mismatch = diverge and kind == "code"
            row = dict(backend="hf-compiled", precision="bf16", draft=draft, variant=variant,
                       k=k, temperature=0.0, prompt=f"{kind}-0", kind=kind, tokens=4,
                       token_ids=[1, 2, 9 if mismatch else 3, 4], decode_seconds=seconds,
                       rounds=1 if k else 4, drafted=k, accepted=2 if k else 0)
            if mismatch:
                row["first_mismatch"] = dict(position=2, plain_top2_logit_gap=0.125)
            rows.append(row)
        save(draft, variant, k, rows)

    decoding("DSpark", "plain_start", 0, 2)
    decoding("DSpark", "plain_end", 0, 2)
    decoding("DSpark", "spec", 7, 0.5)
    # The grouping must also work if the two drafts use the same K and temperature.
    decoding("DFlash", "spec", 7, 1, diverge=True)
    for draft, wall_ms in (("DSpark", 1.5), ("DFlash", 2.5)):
        save(draft, "metrics", 0, [dict(draft=draft, repeats=60, draft_propose_wall_ms=wall_ms,
                                        target_verify_wall_ms=3.0)])

    output = tmp_path / "summaries"
    monkeypatch.setattr(report_dflash, "RESULTS", output)
    monkeypatch.setattr(sys, "argv", ["report_dflash.py", str(folder)])
    report_dflash.main()

    summary = json.loads((output / "dspark_summary.json").read_text())
    assert summary["drafts"] == ["DFlash", "DSpark"]
    assert {draft: row["draft_propose_wall_ms"] for draft, row in summary["metrics"].items()} == {
        "DFlash": 2.5, "DSpark": 1.5,
    }
    for scope in (summary, *summary["by_kind"].values()):
        assert list(scope["baselines"]) == ["compiled"]
        assert scope["baselines"]["compiled"]["tokens"] == (16 if scope is summary else 8)
        assert {row["draft"]: row["speedup_vs_compiled_plain"] for row in scope["spec"]} == {
            "DFlash": 2.0, "DSpark": 4.0,
        }
    dflash = next(row for row in summary["spec"] if row["draft"] == "DFlash")
    assert dflash["first_differing_positions"] == {"code-0": 2}
    assert dflash["largest_plain_top2_logit_gap"] == 0.125
    header, *lines = capsys.readouterr().out.splitlines()
    assert header.split()[:3] == ["Prompts", "Draft", "Decoder"]
    assert [line.split()[1] for line in lines if line.startswith("all ")] == ["-", "DFlash", "DSpark"]
    assert "Median pass wall time (DFlash, 60 repeats): draft 2.50 ms, target verify 3.00 ms" in lines
    assert "Median pass wall time (DSpark, 60 repeats): draft 1.50 ms, target verify 3.00 ms" in lines
