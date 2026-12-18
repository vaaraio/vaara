# SPDX-FileCopyrightText: 2026 Henri Sirkkavaara
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generated-input properties for the receipt's JCS evidence digest.

The receipt profile states ``evidenceRef.canonicalization`` is
``jcs-rfc8785``: a verifier recomputes ``sha256(JCS(evidence))`` from the
evidence object it reads off disk. These properties hold that true for
inputs nobody wrote by hand:

* JCS is a fixed point under a JSON round trip.
* The bytes the sink writes read back to the same digest.
* Every decision the trail records verifies, and any change to one evidence
  string breaks the digest.
* An evidence object the canonical form cannot carry (a float, an integer
  outside the I-JSON range, a lone surrogate) is refused as ``ValueError``,
  the error the verifier's callers catch, never a different exception class.

Each bug found here stays as an ``@example`` so it is tried first next run.
"""

from __future__ import annotations

import importlib
import json
import sqlite3

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("rfc8785")
pytest.importorskip("hypothesis")

from hypothesis import HealthCheck, example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from vaara._strict_json import loads_strict  # noqa: E402
from vaara.attestation._attest_canonical import canonical_json  # noqa: E402
from vaara.audit.sqlite_backend import SQLiteAuditBackend  # noqa: E402

dr = importlib.import_module("vaara.audit.decision_receipts")

# I-JSON (RFC 7493) integers, the range RFC 8785 section 3.2.2.3 can carry.
_SAFE = 2**53 - 1

# Text a JSON document can carry and JCS can serialise: any code point
# except lone surrogates, which UTF-8 cannot encode.
_TEXT = st.text(st.characters(exclude_categories=("Cs",)), max_size=40)

_SCALAR = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-_SAFE, max_value=_SAFE),
    _TEXT,
)

JSON_VALUES = st.recursive(
    _SCALAR,
    lambda inner: st.one_of(
        st.lists(inner, max_size=5),
        st.dictionaries(_TEXT, inner, max_size=5),
    ),
    max_leaves=25,
)


@given(JSON_VALUES)
@example({"é": 1, "é": 2, "\U0001f600": 3, "ﬁ": 4})
@example("  \x00\x1f\x7f")
@example([-_SAFE, _SAFE, 0])
def test_jcs_is_a_fixed_point_under_a_json_round_trip(value):
    once = canonical_json(value)
    assert canonical_json(json.loads(once)) == once


@given(JSON_VALUES)
@example({"reason": "퟿￿\U0010ffff"})
def test_the_sink_file_form_reads_back_to_the_same_digest(value):
    # The sink writes json.dumps(body, indent=2, sort_keys=True): ASCII
    # escapes, a different key order and whitespace. The verifier reads it
    # with loads_strict and must reach the digest the signer computed.
    body = {"evidence": value}
    on_disk = json.dumps(body, indent=2, sort_keys=True) + "\n"
    assert dr._digest(loads_strict(on_disk)["evidence"]) == dr._digest(value)


_ID = st.text(st.characters(exclude_categories=("Cs",)), min_size=1, max_size=30)


@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    decision=st.sampled_from(["allow", "deny", "escalate"]),
    agent=_ID,
    tool=_ID,
    reason=_TEXT,
    risk=st.floats(min_value=0, max_value=1, allow_nan=False),
    index=st.integers(min_value=0, max_value=20),
)
@example(decision="deny", agent="a\u0000b", tool="\U0001f600", reason=" ", risk=0.1, index=0)
def test_every_recorded_decision_verifies_and_any_edit_breaks_it(
    tmp_path_factory, decision, agent, tool, reason, risk, index
):
    tmp = tmp_path_factory.mktemp("trail")
    db = tmp / "audit.db"
    trail = SQLiteAuditBackend(db).load_trail()
    trail.record_decision(
        action_id="a-1", agent_id=agent, tool_name=tool,
        decision=decision, reason=reason, risk_score=risk,
    )
    files = sorted((tmp / "receipts").rglob("*.json"))
    assert len(files) == 1
    with sqlite3.connect(db) as con:
        hashes = dict(con.execute("SELECT record_id, record_hash FROM audit_records"))
    check = dr.verify_receipt_file(files[0], trail_hashes=hashes)
    assert check.signature_ok and check.evidence_ok and check.trail_ok, check.detail

    body = json.loads(files[0].read_text(encoding="utf-8"))
    strings = sorted(k for k, v in body["evidence"].items() if isinstance(v, str))
    key = strings[index % len(strings)]
    body["evidence"][key] += "x"
    pub = (tmp / "receipts" / dr.PUBKEY_NAME).read_bytes()
    edited = dr.verify_receipt_body(body, public_key_pem=pub)
    assert edited.evidence_ok is False


@pytest.mark.parametrize(
    "bad",
    [
        {"riskScore": 0.5},
        {"riskScore": 2**53},
        {"riskScore": -(2**53)},
        {"reason": "\ud800"},
        {"nested": [{"x": 1.0}]},
    ],
    ids=["float", "int-over", "int-under", "lone-surrogate", "nested-float"],
)
def test_evidence_jcs_cannot_carry_is_refused_as_value_error(tmp_path, bad):
    db = tmp_path / "audit.db"
    trail = SQLiteAuditBackend(db).load_trail()
    trail.record_decision(
        action_id="a-1", agent_id="agent", tool_name="t",
        decision="allow", reason="r", risk_score=0.25,
    )
    (path,) = sorted((tmp_path / "receipts").rglob("*.json"))
    body = json.loads(path.read_text(encoding="utf-8"))
    body["evidence"].update(bad)
    pub = (tmp_path / "receipts" / dr.PUBKEY_NAME).read_bytes()
    with pytest.raises(ValueError):
        dr.verify_receipt_body(body, public_key_pem=pub)
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError):
        dr.verify_receipt_file(path)
