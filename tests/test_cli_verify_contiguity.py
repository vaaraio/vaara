"""Tests for ``vaara verify-contiguity`` — gap detection over authorization receipts.

The CLI reads the ``evidence`` half of each ``*-authz.json`` file and reports
whether the per-boundary completeness sequence is contiguous. These tests drive
the surface with authz-shaped files; the signing path is covered elsewhere.
"""

from __future__ import annotations

import json
from pathlib import Path

from vaara.cli import main

BOUNDARY = "vaara-mcp-proxy"


def _authz(
    d: Path, seq: int, running_count: int, boundary: str = BOUNDARY
) -> Path:
    payload = {
        "record": {},
        "evidence": {
            "schema": "vaara.authorization/v0",
            "completeness": {
                "boundaryId": boundary,
                "seq": seq,
                "runningCount": running_count,
            },
        },
    }
    path = d / f"{boundary}-{seq:04d}-aaaa-authz.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _stream(d: Path, n: int, boundary: str = BOUNDARY) -> None:
    for i in range(n):
        _authz(d, i, i + 1, boundary)


def test_complete_stream_exits_zero(tmp_path, capsys):
    _stream(tmp_path, 5)
    rc = main(["verify-contiguity", str(tmp_path)])
    assert rc == 0
    assert "contiguous" in capsys.readouterr().out


def test_dropped_middle_exits_one_and_names_gap(tmp_path, capsys):
    _stream(tmp_path, 5)
    _authz(tmp_path, 2, 3).unlink()  # drop seq 2
    rc = main(["verify-contiguity", str(tmp_path)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "INCOMPLETE" in out
    assert "missing seq: 2" in out


def test_json_output(tmp_path, capsys):
    _stream(tmp_path, 3)
    rc = main(["verify-contiguity", str(tmp_path), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is True
    assert data["expected"] == 3
    assert data["missingSeqs"] == []


def test_no_receipts_is_usage_error(tmp_path, capsys):
    rc = main(["verify-contiguity", str(tmp_path)])
    assert rc == 2
    assert "no authorization receipts" in capsys.readouterr().err


def test_multiple_boundaries_need_explicit_boundary(tmp_path, capsys):
    _stream(tmp_path, 2, "boundary-a")
    _stream(tmp_path, 3, "boundary-b")
    rc = main(["verify-contiguity", str(tmp_path)])
    assert rc == 2
    assert "multiple boundaries" in capsys.readouterr().err

    rc = main(["verify-contiguity", str(tmp_path), "--boundary", "boundary-b"])
    assert rc == 0
    assert "contiguous" in capsys.readouterr().out


def _seal_file(d: Path, total: int, boundary: str = BOUNDARY) -> Path:
    payload = {
        "record": {},
        "evidence": {
            "schema": "vaara.authorization/v0",
            "completeness": {
                "boundaryId": boundary,
                "sealed": True,
                "total": total,
            },
        },
    }
    path = d / f"{boundary}-seal-aaaa-authz.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_a_cut_tail_is_consistent_not_complete(tmp_path, capsys):
    _stream(tmp_path, 5)
    _authz(tmp_path, 3, 4).unlink()
    _authz(tmp_path, 4, 5).unlink()  # the last two receipts are gone
    rc = main(["verify-contiguity", str(tmp_path)])
    assert rc == 0  # exit code unchanged: nothing held contradicts itself
    out = capsys.readouterr().out
    assert "consistent" in out
    assert "no seal held" in out
    assert "no anchor checked" in out
    assert "complete," not in out


def test_json_says_whether_a_seal_was_held_and_that_no_anchor_was_checked(
    tmp_path, capsys
):
    _stream(tmp_path, 3)
    assert main(["verify-contiguity", str(tmp_path), "--json"]) == 0
    unsealed = json.loads(capsys.readouterr().out)
    assert unsealed["sealed"] is False
    assert unsealed["anchorChecked"] is False

    _seal_file(tmp_path, 3)
    assert main(["verify-contiguity", str(tmp_path), "--json"]) == 0
    sealed = json.loads(capsys.readouterr().out)
    assert sealed["sealed"] is True
    assert sealed["anchorChecked"] is False


# An empty set is its own verdict (exit 3), never a pass: a peer implementer
# shipped "empty verifies" and fixed it the same way (SCITT list, 16.11.2026).


def test_files_without_completeness_exit_three_as_empty(tmp_path, capsys):
    (tmp_path / "a-authz.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b-authz.json").write_text(
        json.dumps({"evidence": {"schema": "vaara.authorization/v0"}}),
        encoding="utf-8",
    )
    rc = main(["verify-contiguity", str(tmp_path)])
    assert rc == 3
    assert "EMPTY" in capsys.readouterr().out


def test_empty_json_says_empty(tmp_path, capsys):
    (tmp_path / "a-authz.json").write_text("{}", encoding="utf-8")
    rc = main(["verify-contiguity", "--json", str(tmp_path)])
    assert rc == 3
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["verdict"] == "empty"


def test_a_boundary_not_in_the_set_exits_three(tmp_path, capsys):
    _stream(tmp_path, 3)
    rc = main(["verify-contiguity", "--boundary", "other", str(tmp_path)])
    assert rc == 3


def test_a_seal_over_zero_exits_zero(tmp_path, capsys):
    (tmp_path / "seal-authz.json").write_text(
        json.dumps(
            {"evidence": {"completeness": {
                "boundaryId": BOUNDARY, "sealed": True, "total": 0}}}
        ),
        encoding="utf-8",
    )
    rc = main(["verify-contiguity", "--json", str(tmp_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "consistent"
    assert out["sealed"] is True


def test_json_verdicts_for_pass_and_gap(tmp_path, capsys):
    _stream(tmp_path, 3)
    assert main(["verify-contiguity", "--json", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "consistent"
    _authz(tmp_path, 1, 2).unlink()
    assert main(["verify-contiguity", "--json", str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "incomplete"
