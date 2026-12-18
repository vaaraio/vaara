# SPDX-FileCopyrightText: 2026 Henri Sirkkavaara
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gap-evident completeness over a stream of authorization receipts.

The per-boundary sequence assigned at issuance is contiguous by construction
(see ``vaara.integrations._mcp_attest.AttestPairEmitter._next_completeness``).
This module checks that property after the fact, over the evidence records a
third party holds, with no access to the issuer and no external witness: a
missing ``seq`` is a provable gap, and the highest ``runningCount`` makes a
short set self-evidently incomplete.

The input is a list of ``vaara.authorization/v0`` evidence records (the
``evidence`` half of each persisted authorization receipt). Records without a
``completeness`` block are ignored: completeness is opt-in, and a stream that
never asserted a sequence has nothing to be incomplete against.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

from vaara.attestation._attest_canonical import canonical_json

# SPEC.md section 1: "jcs-rfc8785", "JCS" and "jcs-json-v1" are accepted
# aliases for the same algorithm; consumers MUST accept all three.
_JCS_ALIASES = ("jcs-rfc8785", "JCS", "jcs-json-v1")


def evidence_binding_ok(receipt: dict[str, Any]) -> bool:
    """The receipt's ``evidence`` block binds to its signed ``evidenceRef.digest``.

    A full authorization receipt is ``{"record": ..., "evidence": ...}``. The
    ES256 signature covers the ``record`` half only; ``maxClass`` and the rest of
    ``evidence`` are unsigned. What carries them under signature is this binding:
    the signed ``record.decisionDerived.evidenceRef.digest`` is ``sha256:`` +
    JCS(evidence). Recomputing and comparing proves the evidence is the evidence
    that was signed, so a relabeled ``maxClass`` is rejected even though the record
    signature still verifies.

    Returns ``False`` when the structure is missing, the canonicalization is not
    ``JCS``, or the digest does not match. It does NOT verify the signature
    itself: the digest is under signature only if the signature over the record
    also verifies, so a caller that needs the full guarantee against a key must
    pair this with signature verification. Without a key, this still defeats the
    naive relabel (mutate ``maxClass``, leave the digest), which is the attack a
    held-set-alone gate is exposed to.
    """
    if not isinstance(receipt, dict):
        return False
    evidence = receipt.get("evidence")
    record = receipt.get("record")
    if not isinstance(evidence, dict) or not isinstance(record, dict):
        return False
    derived = record.get("decisionDerived")
    ref = derived.get("evidenceRef") if isinstance(derived, dict) else None
    if not isinstance(ref, dict) or ref.get("canonicalization") not in _JCS_ALIASES:
        return False
    signed = ref.get("digest")
    if not isinstance(signed, str):
        return False
    return "sha256:" + hashlib.sha256(canonical_json(evidence)).hexdigest() == signed


@dataclass(frozen=True)
class ContiguityReport:
    """The result of checking one coverage boundary for gaps.

    ``ok`` is true only when the held records form a contiguous ``0..expected-1``
    run with consistent running counts and no duplicates. It says the held set
    agrees with itself, not that the run is whole: a tail removed before the set
    was held leaves nothing to see unless a seal was held (``sealed``) or an
    external anchor was checked, and this check reads no anchor. ``missing_seqs``
    names the gaps; ``expected`` is the count the latest receipt asserts exists,
    so a short set reports the tail it is missing.

    ``worst_case_class`` is the ``maxClass`` a sealing record carried, when one
    did: the highest action class the boundary authorized. A dropped record took
    its own contents with it, so the most a gap could have hidden is an action of
    this class. It lets a holder bound a gap's worst case from the held set
    alone, with no issuer. ``None`` when no seal named a class.

    ``duplicates`` names each seq held more than once and what was found there:
    ``fork`` when the records differ, ``replay`` when every copy is the same
    record. Both fail the set; the kind tells a holder whether the issuer kept
    two histories or a record was handed over twice.

    ``empty`` is true when the set held no completeness block for the boundary
    at all: no sequenced receipt and no seal. Nothing held proves nothing, so an
    empty set is never ``ok``; it is its own verdict, distinct from a gap, so a
    holder can tell "wrong input or a recorder that never ran" from "a record
    was dropped". A seal asserting ``total: 0`` is not empty: the issuer stated
    the run had no decisions, and that set is ``ok``.
    """

    boundary_id: str
    present: int
    expected: int
    missing_seqs: list[int]
    duplicate_seqs: list[int]
    count_mismatches: list[dict[str, int]]
    ok: bool
    worst_case_class: Optional[str] = None
    sealed: bool = False
    duplicates: list[dict[str, Any]] = field(default_factory=list)
    empty: bool = False

    @property
    def verdict(self) -> str:
        """``consistent``, ``incomplete`` or ``empty``."""
        if self.empty:
            return "empty"
        return "consistent" if self.ok else "incomplete"

    def gap_report(self) -> str:
        """A short human-readable verdict naming any gaps."""
        if self.empty:
            return (
                f"boundary {self.boundary_id!r}: EMPTY, no completeness held "
                f"(no sequenced receipt and no seal for this boundary); "
                f"nothing verified"
            )
        if self.ok:
            if self.expected == 0:
                return (
                    f"boundary {self.boundary_id!r}: consistent, run sealed at 0 "
                    f"receipts, no anchor checked"
                )
            seal = "seal held" if self.sealed else "no seal held"
            return (
                f"boundary {self.boundary_id!r}: consistent, {self.present} receipt(s), "
                f"seq 0..{self.expected - 1} contiguous, "
                f"highest count held {self.expected}, {seal}, no anchor checked"
            )
        lines = [f"boundary {self.boundary_id!r}: INCOMPLETE"]
        lines.append(
            f"  asserted {self.expected}, hold {self.present}"
        )
        if self.missing_seqs:
            lines.append(f"  missing seq: {_compact(self.missing_seqs)}")
            if self.worst_case_class is not None:
                lines.append(
                    f"  gap worst-case: action class up to "
                    f"{self.worst_case_class!r} may be unrecorded"
                )
        for dup in self.duplicates:
            what = "different records" if dup["kind"] == "fork" else "same record"
            lines.append(f"  duplicate seq: {dup['seq']} ({what})")
        for mm in self.count_mismatches:
            lines.append(
                f"  count mismatch at seq {mm['seq']}: "
                f"runningCount={mm['runningCount']}, expected {mm['seq'] + 1}"
            )
        return "\n".join(lines)


def _compact(seqs: list[int]) -> str:
    """Render a sorted int list as comma-separated ranges, e.g. ``3, 5-7``."""
    if not seqs:
        return ""
    out: list[str] = []
    start = prev = seqs[0]
    for n in seqs[1:]:
        if n == prev + 1:
            prev = n
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = n
    out.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(out)


def completeness_from_execution_receipts(
    receipts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Project execution receipts into the shape ``verify_contiguity`` reads.

    The two halves of the pair carry their completeness block in different
    places, for reasons that belong to each format. An authorization receipt
    puts it in the evidence document, whose digest the signed record pins. An
    execution receipt has no evidence document, so the block rides in
    ``receiptAsserted``, the issuer block, and is covered by the signature
    directly.

    Rather than teach the checker two shapes, this lifts the execution block to
    where the checker already looks. ``verify_contiguity`` stays as it is, seal
    handling and all.

    Receipts with no completeness block are skipped rather than counted as gaps.
    A receipt minted before the field existed is not evidence that a receipt is
    missing, and treating it as one would report every historical run as broken.

    The caller is expected to have verified each receipt's signature first. This
    reads the blocks as given; an unverified receipt's sequence number is a
    claim, not a fact.
    """
    out: list[dict[str, Any]] = []
    for r in receipts:
        if not isinstance(r, dict):
            continue
        asserted = r.get("receiptAsserted")
        if not isinstance(asserted, dict):
            continue
        block = asserted.get("completeness")
        if isinstance(block, dict):
            # The whole receipt rides along so two different receipts at one
            # seq read as a fork and a copy of one as a replay.
            out.append({"completeness": block, "receipt": r})
    return out


def _completeness_records(
    evidence_records: list[dict[str, Any]],
    boundary_id: Optional[str],
    records: Optional[list[Any]] = None,
) -> tuple[str, list[tuple[dict[str, Any], Any]]]:
    """Select the completeness blocks for one boundary and resolve its id.

    Each block comes paired with the record it was read from (``records[i]``
    when given, else the evidence record itself), which decides fork or replay.
    Raises ``ValueError`` if no boundary is given and the records span more than
    one, since the caller must say which boundary they mean.
    """
    wholes = evidence_records if records is None else records
    pairs = [
        (ev["completeness"], whole)
        for ev, whole in zip(evidence_records, wholes)
        if isinstance(ev, dict) and isinstance(ev.get("completeness"), dict)
    ]
    if boundary_id is not None:
        return boundary_id, [
            (b, w) for b, w in pairs if b.get("boundaryId") == boundary_id
        ]
    boundaries = {b.get("boundaryId") for b, _ in pairs}
    boundaries.discard(None)
    if len(boundaries) > 1:
        raise ValueError(
            "records span multiple boundaries "
            f"({sorted(str(b) for b in boundaries)}); pass boundary_id"
        )
    resolved = next(iter(boundaries)) if boundaries else ""
    return str(resolved), pairs


def _duplicate_kinds(pairs: list[tuple[dict[str, Any], Any]]) -> list[dict[str, Any]]:
    """Name each seq held more than once: ``fork`` or ``replay``.

    Copies are compared as canonical JSON, so the same record re-serialized with
    other whitespace or key order is still the same record. Any two copies that
    differ make the seq a fork, even beside an exact copy.
    """
    by_seq: dict[int, list[bytes]] = {}
    for block, whole in pairs:
        by_seq.setdefault(int(block["seq"]), []).append(canonical_json(whole))
    return [
        {"seq": seq, "kind": "replay" if len(set(copies)) == 1 else "fork"}
        for seq, copies in sorted(by_seq.items())
        if len(copies) > 1
    ]


def verify_contiguity(
    evidence_records: list[dict[str, Any]],
    boundary_id: Optional[str] = None,
    records: Optional[list[Any]] = None,
) -> ContiguityReport:
    """Check a set of authorization-evidence records for gaps under one boundary.

    ``evidence_records`` is the ``evidence`` half of each authorization receipt.
    With ``boundary_id`` omitted, the boundary is inferred when the records name
    exactly one. The check is pure and offline: it needs only the held records.

    A receipt is missing when its ``seq`` does not appear and the latest
    ``runningCount`` says it should. ``runningCount`` must equal ``seq + 1`` for
    every held record, or the count itself is inconsistent. A failing report
    names the specific receipts absent. A passing one says the held set is
    consistent with itself; it does not say nothing was cut off the end.

    A set holding no completeness block for the boundary (no records, records
    without one, or a ``boundary_id`` the set does not name) is reported
    ``empty`` and is never ``ok``: an empty set proves nothing. Only a seal
    asserting ``total: 0`` makes a zero-receipt run pass.

    An optional sealing block (``{"sealed": True, "total": N}``) finalizes a run
    and lets a dropped tail be caught; without it, dropping the last record(s)
    is invisible from the held set alone. See the inline note below. The seal may
    also carry ``maxClass`` (the highest action class the boundary authorized),
    surfaced as ``worst_case_class`` so a gap's worst case is read held-set-alone.
    ``maxClass`` is read off the evidence as given and is unsigned on its own; it
    is trustworthy only if the caller has verified each receipt's signature and
    ``evidence_binding_ok`` (see ``enforce_on_sealed_class``).

    Two records at one ``seq`` fail the set. ``records``, when given, is the
    whole receipt each evidence record came from, index for index; the report
    then names a seq ``fork`` when those receipts differ and ``replay`` when
    they are the same receipt. Without it the evidence records are compared.
    """
    if records is not None and len(records) != len(evidence_records):
        raise ValueError("records must pair one to one with evidence_records")
    boundary, pairs = _completeness_records(evidence_records, boundary_id, records)
    blocks = [b for b, _ in pairs]
    # A sealing block (``{"sealed": True, "total": N}``) pins the run length
    # independently of the held decision records. It is optional and additive: a
    # stream carrying only ``{seq, runningCount}`` blocks behaves exactly as
    # before. When a seal is present, a dropped tail still shows as missing even
    # though the dropped records took their own ``seq`` with them. A suffix that
    # also suppresses the seal stays outside held-set-alone detection; an
    # external anchor (e.g. an rfc3161 timestamp over the run) closes that.
    seq_pairs = [(b, w) for b, w in pairs if not b.get("sealed")]
    seq_blocks = [b for b, _ in seq_pairs]
    sealed = any(b.get("sealed") for b in blocks)
    sealed_total = max(
        (int(b["total"]) for b in blocks if b.get("sealed")), default=0
    )
    # The seal may name the boundary's highest action class. A gap could have
    # hidden an action of at most this class, so it bounds the worst case from
    # the held set alone. Class labels carry no generic ordering here, so we
    # surface the first one a seal asserts (one seal per boundary in practice).
    worst_case_class = next(
        (
            str(b["maxClass"])
            for b in blocks
            if b.get("sealed") and b.get("maxClass") is not None
        ),
        None,
    )

    if not seq_blocks:
        # Nothing but a possible seal. A seal asserting N over zero held records
        # is a fully-dropped run; a seal asserting 0 is a stated empty run. No
        # seal and no records is EMPTY: nothing held, so nothing is verified,
        # and it must never read as a pass.
        return ContiguityReport(
            boundary_id=boundary,
            present=0,
            expected=sealed_total,
            missing_seqs=list(range(sealed_total)),
            duplicate_seqs=[],
            count_mismatches=[],
            ok=(sealed and sealed_total == 0),
            worst_case_class=worst_case_class,
            sealed=sealed,
            empty=not sealed,
        )

    seqs = [int(b["seq"]) for b in seq_blocks]
    counts = [int(b["runningCount"]) for b in seq_blocks]
    max_seq = max(seqs)
    max_running = max(counts)
    # What the stream claims exists: the furthest seq, a runningCount that
    # outruns it (a later receipt was dropped, taking its own seq with it), or
    # the sealed total when the run was finalized.
    expected = max(max_seq + 1, max_running, sealed_total)

    seq_counts = Counter(seqs)
    duplicate_seqs = sorted(s for s, n in seq_counts.items() if n > 1)
    duplicates = _duplicate_kinds(seq_pairs)
    missing_seqs = sorted(set(range(expected)) - set(seqs))
    count_mismatches = [
        {"seq": int(b["seq"]), "runningCount": int(b["runningCount"])}
        for b in seq_blocks
        if int(b["runningCount"]) != int(b["seq"]) + 1
    ]

    present = len(seq_blocks)
    ok = (
        not missing_seqs
        and not duplicate_seqs
        and not count_mismatches
        and present == expected
    )
    return ContiguityReport(
        boundary_id=boundary,
        present=present,
        expected=expected,
        missing_seqs=missing_seqs,
        duplicate_seqs=duplicate_seqs,
        count_mismatches=count_mismatches,
        ok=ok,
        worst_case_class=worst_case_class,
        sealed=sealed,
        duplicates=duplicates,
    )


@dataclass(frozen=True)
class ClassGateDecision:
    """A chain recipient's permit/deny for its own next unattended action.

    The decision is read from a boundary's sealed worst-case class alone: the
    consumer holds a policy set of action classes it will proceed under
    (``permitted_classes``) and permits iff the sealed ``worst_case_class`` is a
    member of that set. ``reason`` is one of ``permitted`` (sealed class is in
    the set), ``class_not_permitted`` (sealed class is outside it), or
    ``unbounded_no_sealed_class`` (no seal named a class, so a gap's worst case
    is unbounded). It is a membership test, not an ordering over class labels
    (SPEC 5.3 computes no such ordering), so it adds no rank the spec withholds.
    """

    boundary_id: str
    permit: bool
    reason: str
    worst_case_class: Optional[str]
    permitted_classes: list[str]

    def gate_report(self) -> str:
        """A short human-readable verdict naming the gated class."""
        if self.reason == "permitted":
            return (
                f"boundary {self.boundary_id!r}: PERMIT "
                f"(sealed worst-case class {self.worst_case_class!r} is permitted)"
            )
        if self.reason == "class_not_permitted":
            return (
                f"boundary {self.boundary_id!r}: DENY "
                f"(sealed worst-case class {self.worst_case_class!r} not in "
                f"permitted set {sorted(self.permitted_classes)!r})"
            )
        return (
            f"boundary {self.boundary_id!r}: DENY "
            "(no sealed action class; a gap's worst case is unbounded, fail-closed)"
        )


def enforce_on_sealed_class(
    evidence_records: list[dict[str, Any]],
    permitted_classes: Any,
    boundary_id: Optional[str] = None,
) -> ClassGateDecision:
    """Gate the next unattended action on a boundary's sealed worst-case class.

    This consumes the v1.7.0 seal at enforcement time. ``verify_contiguity``
    surfaces a seal's ``maxClass`` as ``worst_case_class``: the highest action
    class the boundary authorized, and so the most a gap inside it could have
    hidden. A chain recipient gates its own next step by **membership**: it
    holds ``permitted_classes`` (the classes it will proceed under unattended)
    and permits iff the sealed class is one of them; it **fails closed** when no
    class is sealed. The check is held-set-alone: it reads the bound off the
    boundary and does not re-derive the chain or query a log.

    The key property is that a permitted sealed class permits **even when the
    boundary has a gap**, because the seal bounds the missing record's worst
    case at ``maxClass``. The gate does not need the dropped record; it needs
    only the bound the seal already committed.

    Integrity assumption (load-bearing): this reads ``maxClass`` off the
    ``evidence`` halves it is given and does NOT verify signatures or the
    evidence binding. ``maxClass`` is unsigned on its own; it rides under
    signature only via ``record.decisionDerived.evidenceRef.digest`` ==
    ``sha256:`` + JCS(evidence). A caller MUST therefore pass evidence taken from
    receipts whose signature verifies AND whose ``evidence_binding_ok`` holds,
    else an agent loosens the gate by relabeling an irreversible action's class
    into a permitted one with the record signature still intact. Use
    ``evidence_binding_ok`` (and a signature check against the issuer key) before
    calling, or call ``vaara enforce-by-class`` which does this for you.

    Scope (honest by construction): even with verified, bound evidence, the bound
    is trustworthy under the honest issuer whose seal commits before any tail is
    trimmed. A dishonest issuer that *under-seals* the class is not caught here;
    that case falls to reconciliation against the issuer's log, not to this
    held-set-alone gate. The gate consumes a committed bound; it does not detect a
    lying seal.

    ``boundary_id`` is inferred when the records name exactly one boundary;
    ``verify_contiguity`` raises ``ValueError`` if they span several and none is
    given, so the caller must disambiguate (a usage error, not a deny).
    """
    permitted = [str(c) for c in permitted_classes]
    report = verify_contiguity(evidence_records, boundary_id=boundary_id)
    sealed_class = report.worst_case_class
    if sealed_class is None:
        return ClassGateDecision(
            boundary_id=report.boundary_id,
            permit=False,
            reason="unbounded_no_sealed_class",
            worst_case_class=None,
            permitted_classes=permitted,
        )
    permit = sealed_class in permitted
    return ClassGateDecision(
        boundary_id=report.boundary_id,
        permit=permit,
        reason="permitted" if permit else "class_not_permitted",
        worst_case_class=sealed_class,
        permitted_classes=permitted,
    )
