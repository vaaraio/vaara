"""Verifiers refuse JSON that two readers could read differently.

A member repeated in one object reads as its last value to Python and as its
first to a first-wins parser, so one artifact means two things. `vaara trail
verify` has refused that since its own loader (audit/verify.py `_loads`); the
decision-receipt check, `verify-bundle` and `verify-record` read with plain
`json.loads` and accepted it. Measured 2026-11-13 on main c839d56e with the
shipped commands: a decision receipt whose evidence carried
`"decision": "deny"` before the real `"decision": "allow"` verified OK (a
first-wins reader sees deny).

Also: a decision receipt whose backLink.attestationDigest has no `sha256:`
tag, re-signed by the issuer key, verified OK. The emitter already refuses
to write one and the CDDL (ietf/vaara-receipt.cddl) requires the tag; the
reader now refuses it too, rather than assuming an algorithm.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import pytest

for _mod in ("rfc8785", "cryptography"):
    if importlib.util.find_spec(_mod) is None:
        pytest.skip("attestation extra not installed", allow_module_level=True)

from cryptography.hazmat.primitives import serialization  # noqa: E402

from vaara._strict_json import DuplicateMember, loads_strict  # noqa: E402
from vaara.audit.sqlite_backend import SQLiteAuditBackend  # noqa: E402
from vaara.cli import main  # noqa: E402

dr = importlib.import_module("vaara.audit.decision_receipts")

VECTORS = Path(__file__).resolve().parent / "vectors"
BUNDLE = VECTORS / "bundle_doc_v0" / "bundles" / "all_lenses_pass.json"
RECORDS = VECTORS / "record_conformance_v0" / "records"


def _repeat_first_member(text: str) -> str:
    """Same document, its first top-level member written twice with one value."""
    doc = json.loads(text)
    key = next(iter(doc))
    body = text.strip()
    return "{" + json.dumps(key) + ": " + json.dumps(doc[key]) + ", " + body[1:]


# ── the loader ───────────────────────────────────────────────────────────────


def test_loader_reads_plain_json():
    assert loads_strict('{"a": 1, "b": {"c": [1, {"d": 2}]}}') == {
        "a": 1, "b": {"c": [1, {"d": 2}]}}


@pytest.mark.parametrize("text", [
    '{"a": 1, "a": 1}',                      # first level, same value
    '{"a": 1, "b": 2, "a": 3}',              # first level, last member
    '{"x": {"a": 1, "a": 2}}',               # nested object
    '{"x": [{"y": 1}, {"a": 1, "b": 0, "a": 1}]}',  # object inside an array
])
def test_loader_refuses_a_repeated_member_at_any_depth(text):
    with pytest.raises(DuplicateMember, match='duplicate member "a"'):
        loads_strict(text)


def test_duplicate_member_is_a_value_error():
    # Callers that already turn ValueError into "unreadable" keep working.
    assert issubclass(DuplicateMember, ValueError)


# ── decision receipts (vaara receipt verify-decision) ────────────────────────


def _trail(tmp_path: Path):
    db = tmp_path / "trail" / "audit.db"
    db.parent.mkdir()
    trail = SQLiteAuditBackend(db).load_trail()
    trail.record_decision(action_id="a-1", agent_id="agent-1", tool_name="hr.update",
                          decision="allow", reason="test allow", risk_score=0.2)
    files = sorted((db.parent / "receipts").rglob("*.json"))
    files = [f for f in files if f.parent.name != "receipts" or f.suffix == ".json"]
    receipt = next(f for f in files if f.name != "issuer-es256.pub.pem")
    return db, receipt


def _hashes(db: Path) -> dict[str, str]:
    import sqlite3
    with sqlite3.connect(db) as con:
        return dict(con.execute("SELECT record_id, record_hash FROM audit_records"))


def test_receipt_with_a_first_wins_deny_is_refused(tmp_path):
    db, f = _trail(tmp_path)
    text = f.read_text(encoding="utf-8")
    assert dr.verify_receipt_file(f, trail_hashes=_hashes(db)).ok  # control
    i = text.index('"evidence": {') + len('"evidence": {')
    f.write_text(text[:i] + '"decision": "deny", ' + text[i:], encoding="utf-8")
    with pytest.raises(ValueError, match='duplicate member "decision"'):
        dr.verify_receipt_file(f, trail_hashes=_hashes(db))


def test_receipt_with_a_repeated_top_member_is_refused(tmp_path):
    db, f = _trail(tmp_path)
    f.write_text(_repeat_first_member(f.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate member"):
        dr.verify_receipt_file(f, trail_hashes=_hashes(db))


def test_cli_verify_decision_fails_a_repeated_member(tmp_path, capsys):
    db, f = _trail(tmp_path)
    assert main(["receipt", "verify-decision", "--db", str(db), str(f)]) == 0
    capsys.readouterr()
    f.write_text(_repeat_first_member(f.read_text(encoding="utf-8")), encoding="utf-8")
    rc = main(["receipt", "verify-decision", "--db", str(db), str(f)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "duplicate member" in out


def _resign(db: Path, body: dict) -> dict:
    from vaara.attestation import _decision_emit as emit
    from vaara.attestation.decision import parse_decision_record
    key = serialization.load_pem_private_key(
        (db.parent / "keys" / "receipt-es256.pem").read_bytes(), None)
    rec = parse_decision_record(body["receipt"])
    payload = emit._signing_payload(
        version=rec.version, alg=rec.alg, back_link=rec.back_link,
        decision_derived=rec.decision_derived, issuer_asserted=rec.issuer_asserted)
    body["receipt"]["signature"] = emit.sign_es256(payload, private_key=key)
    return body


def _keys_dir(db: Path) -> Path:
    # The engine keeps the receipt signing key beside the trail or in cwd;
    # the test only needs the one this trail used.
    for cand in (db.parent / "keys", Path.cwd() / "keys"):
        if (cand / "receipt-es256.pem").is_file():
            return cand
    pytest.skip("receipt signing key not found beside the trail")


def test_untagged_back_link_digest_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db, f = _trail(tmp_path)
    keys = _keys_dir(db)
    if keys != db.parent / "keys":
        (db.parent / "keys").mkdir(exist_ok=True)
        (db.parent / "keys" / "receipt-es256.pem").write_bytes(
            (keys / "receipt-es256.pem").read_bytes())
    body = json.loads(f.read_text(encoding="utf-8"))
    control = _resign(db, json.loads(json.dumps(body)))
    f.write_text(json.dumps(control), encoding="utf-8")
    assert dr.verify_receipt_file(f, trail_hashes=_hashes(db)).ok  # re-sign path is right
    digest = body["receipt"]["backLink"]["attestationDigest"]
    body["receipt"]["backLink"]["attestationDigest"] = digest.split(":", 1)[1]
    # The parser must refuse before a signature is even made over it.
    with pytest.raises(Exception, match="sha256:"):
        _resign(db, body)


def test_untagged_back_link_digest_in_a_signed_file_is_refused(tmp_path, monkeypatch):
    """Same receipt signed by a writer that skips our parser: the reader refuses."""
    monkeypatch.chdir(tmp_path)
    db, f = _trail(tmp_path)
    keys = _keys_dir(db)
    from vaara.attestation import _decision_emit as emit
    from vaara.attestation._attest_canonical import canonical_json
    key = serialization.load_pem_private_key((keys / "receipt-es256.pem").read_bytes(), None)
    body = json.loads(f.read_text(encoding="utf-8"))
    env = body["receipt"]
    env["backLink"]["attestationDigest"] = env["backLink"]["attestationDigest"].split(":", 1)[1]
    blocks = {k: env[k] for k in ("version", "alg", "backLink", "decisionDerived", "issuerAsserted")}
    env["signature"] = emit.sign_es256(canonical_json(blocks), private_key=key)
    f.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256:"):
        dr.verify_receipt_file(f, trail_hashes=_hashes(db))


# ── verify-bundle and verify-record ──────────────────────────────────────────


def test_cli_verify_bundle_fails_a_repeated_member(tmp_path, capsys):
    target = tmp_path / "bundle.json"
    target.write_text(BUNDLE.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["verify-bundle", str(target)]) == 0  # control
    capsys.readouterr()
    target.write_text(_repeat_first_member(BUNDLE.read_text(encoding="utf-8")), encoding="utf-8")
    rc = main(["verify-bundle", str(target)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "duplicate member" in err


def _conforming_record() -> Path:
    expected = json.loads((VECTORS / "record_conformance_v0" / "expected.json").read_text())
    for name, want in sorted(expected.items()):
        ok = want.get("conforms") if isinstance(want, dict) else None
        if ok is True and (RECORDS / f"{name}.json").is_file():
            return RECORDS / f"{name}.json"
    return RECORDS / "advisory_refused_with_commitment.json"


def test_cli_verify_record_fails_a_repeated_member(tmp_path, capsys):
    src = _conforming_record()
    assert main(["verify-record", str(src)]) == 0  # control
    capsys.readouterr()
    target = tmp_path / "record.json"
    target.write_text(_repeat_first_member(src.read_text(encoding="utf-8")), encoding="utf-8")
    rc = main(["verify-record", str(target)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "duplicate member" in err


def test_cli_verify_record_fails_a_nested_repeat(tmp_path, capsys):
    src = _conforming_record()
    text = src.read_text(encoding="utf-8")
    doc = json.loads(text)
    nested = next(k for k, v in doc.items() if isinstance(v, dict) and v)
    inner = next(iter(doc[nested]))
    marker = json.dumps(nested) + ": {"
    compact = json.dumps(doc)
    assert marker in compact
    i = compact.index(marker) + len(marker)
    target = tmp_path / "record.json"
    target.write_text(compact[:i] + json.dumps(inner) + ": " + json.dumps(doc[nested][inner])
                      + ", " + compact[i:], encoding="utf-8")
    rc = main(["verify-record", str(target)])
    assert rc == 1
    assert "duplicate member" in capsys.readouterr().err
