# SPDX-FileCopyrightText: 2026 Henri Sirkkavaara
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Signing-mode helpers for SEP-2787 attestation envelopes.

Three signing modes matching the v1 SEP-2787 draft: HS256 (HMAC-SHA256
with shared secret), ES256 (ECDSA P-256, raw r||s concatenation, not
DER), RS256 (RSASSA-PKCS1-v1_5 SHA-256). All signatures are encoded as
hexadecimal strings to match the v1 draft's wire format.

This is an internal helper module. The public surface is in
``vaara.attestation.tool_call_attestation``.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

# Order of the P-256 group. ECDSA (r, s) and (r, n - s) both verify, so a
# signer that emits either gives one signing act two valid encodings. Every
# ES256 signer here emits the low half (s <= n // 2), as in Bitcoin BIP 62
# and Ethereum EIP-2; verifiers still accept both so earlier records verify.
P256_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551


def low_s(s: int) -> int:
    """Return the low-half form of an ECDSA P-256 ``s`` value."""
    return P256_ORDER - s if s > P256_ORDER // 2 else s


def sign_hs256(payload: bytes, *, shared_secret: bytes) -> str:
    return hmac.new(shared_secret, payload, hashlib.sha256).hexdigest()


def verify_hs256(
    payload: bytes,
    *,
    signature_hex: str,
    shared_secret: bytes,
) -> bool:
    expected = hmac.new(shared_secret, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_hex)


def sign_es256(payload: bytes, *, private_key: Any) -> str:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import (
        decode_dss_signature,
    )

    der = private_key.sign(payload, ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der)
    return r.to_bytes(32, "big").hex() + low_s(s).to_bytes(32, "big").hex()


def verify_es256(
    payload: bytes,
    *,
    signature_hex: str,
    public_key: Any,
) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import (
        encode_dss_signature,
    )

    if len(signature_hex) != 128:
        return False
    try:
        raw = bytes.fromhex(signature_hex)
    except ValueError:
        return False
    r = int.from_bytes(raw[:32], "big")
    s = int.from_bytes(raw[32:], "big")
    der = encode_dss_signature(r, s)
    try:
        public_key.verify(der, payload, ec.ECDSA(hashes.SHA256()))
        return True
    except InvalidSignature:
        return False


def sign_rs256(payload: bytes, *, private_key: Any) -> str:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    sig = private_key.sign(payload, padding.PKCS1v15(), hashes.SHA256())
    return sig.hex()


def verify_rs256(
    payload: bytes,
    *,
    signature_hex: str,
    public_key: Any,
) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    try:
        sig = bytes.fromhex(signature_hex)
    except ValueError:
        return False
    try:
        public_key.verify(sig, payload, padding.PKCS1v15(), hashes.SHA256())
        return True
    except InvalidSignature:
        return False
