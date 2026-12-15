# SPDX-FileCopyrightText: 2026 Henri Sirkkavaara
# SPDX-License-Identifier: AGPL-3.0-or-later
"""ES256 signers emit one encoding per signing act (low s), verifiers keep
accepting both halves so records signed before this change still verify."""

from cryptography.hazmat.primitives.asymmetric import ec

from vaara.attestation._attest_signing import (
    P256_ORDER,
    low_s,
    sign_es256,
    verify_es256,
)
from vaara.attestation._receipt_cose import _es256_sign, _es256_verify

HALF = P256_ORDER // 2


def test_low_s_maps_high_half_down_and_keeps_low_half():
    assert low_s(1) == 1
    assert low_s(HALF) == HALF
    assert low_s(HALF + 1) == P256_ORDER - (HALF + 1)
    assert low_s(P256_ORDER - 1) == 1


def test_sign_es256_never_emits_high_s():
    key = ec.generate_private_key(ec.SECP256R1())
    for i in range(64):
        payload = b'{"i":%d}' % i
        sig = sign_es256(payload, private_key=key)
        assert int(sig[64:], 16) <= HALF
        assert verify_es256(payload, signature_hex=sig, public_key=key.public_key())


def test_cose_es256_sign_never_emits_high_s():
    key = ec.generate_private_key(ec.SECP256R1())
    for i in range(64):
        payload = b"cose-%d" % i
        sig = _es256_sign(key, payload)
        assert int.from_bytes(sig[32:], "big") <= HALF
        assert _es256_verify(key.public_key(), sig, payload)


def test_high_s_twin_of_an_earlier_record_still_verifies():
    key = ec.generate_private_key(ec.SECP256R1())
    payload = b'{"earlier":true}'
    sig = sign_es256(payload, private_key=key)
    s = int(sig[64:], 16)
    twin = sig[:64] + (P256_ORDER - s).to_bytes(32, "big").hex()
    assert twin != sig
    assert verify_es256(payload, signature_hex=twin, public_key=key.public_key())
