"""VerdictSigner tests: sign/verify roundtrip, rotation policy, file backend."""
from __future__ import annotations

import pytest

from judge.security.kms import FileKMSBackend
from judge.security.signing import VerdictSigner


pytestmark = pytest.mark.unit


def _signer(tmp_path, clock=None, rotation_seconds=90 * 86400, verify_windows=2):
    kms = FileKMSBackend(tmp_path / "kms")
    return VerdictSigner(
        kms_backend=kms,
        rotation_seconds=rotation_seconds,
        verify_retention_windows=verify_windows,
        clock=clock or (lambda: 0.0),
    )


def test_sign_verify_round_trip(tmp_path):
    signer = _signer(tmp_path)
    payload = b"verdict-canonical-bytes"
    sig = signer.sign(payload)
    assert sig.alg == "ECDSA-P256"
    assert signer.verify(payload, sig) is True
    # Tampered payload fails.
    assert signer.verify(payload + b"x", sig) is False


def test_artifact_signing_roundtrip(tmp_path):
    signer = _signer(tmp_path)
    bundle = b"calibration-bundle-bytes" * 1000
    key_id = signer._kms.get_key_id()
    sig = signer.sign_artifact(bundle)
    assert isinstance(sig, bytes) and len(sig) > 0
    assert signer.verify_artifact(bundle, sig, key_id) is True
    # Tampered bundle fails.
    assert signer.verify_artifact(bundle + b"x", sig, key_id) is False


def test_file_backend_happy_path(tmp_path):
    kms = FileKMSBackend(tmp_path / "kms")
    key_id = kms.get_key_id()
    assert key_id.startswith("file-ecdsa-p256-")
    data = b"hello"
    sig = kms.sign(data, key_id)
    assert kms.verify(data, sig, key_id) is True


def test_rotation_bumps_active_key(tmp_path):
    t = [100.0]

    def clock():
        return t[0]

    signer = _signer(tmp_path, clock=clock)
    kms = signer._kms
    old_id = kms.get_key_id()
    new_id = signer.rotate()
    assert new_id != old_id
    assert kms.get_key_id() == new_id
    # Old key retirement recorded in signer.
    assert old_id in signer._retired_at


def test_old_signature_valid_within_retention(tmp_path):
    t = [100.0]

    def clock():
        return t[0]

    # 100s rotation, 2 windows => valid-after-retirement for 200s.
    signer = _signer(tmp_path, clock=clock, rotation_seconds=100, verify_windows=2)
    sig_before = signer.sign(b"payload")
    # Now rotate. Old signature must still verify immediately.
    signer.rotate()
    t[0] = 150.0  # 50s after retirement
    assert signer.verify(b"payload", sig_before) is True
    # And still valid at 180s (within 200s window).
    t[0] = 280.0  # 180s after retirement
    assert signer.verify(b"payload", sig_before) is True


def test_old_signature_rejected_past_retention(tmp_path):
    t = [100.0]

    def clock():
        return t[0]

    signer = _signer(tmp_path, clock=clock, rotation_seconds=100, verify_windows=2)
    sig_before = signer.sign(b"payload")
    signer.rotate()
    # Advance well past 2 × 100 = 200s after retirement.
    t[0] = 500.0  # 400s after retirement
    assert signer.verify(b"payload", sig_before) is False


def test_signer_verify_is_independent_of_kms_disk_presence(tmp_path):
    signer = _signer(tmp_path)
    sig = signer.sign(b"ok")
    # Verification of ACTIVE key must pass regardless of whether we've
    # recorded anything in _retired_at.
    assert signer.verify(b"ok", sig) is True


def test_verify_rejects_malformed_signature(tmp_path):
    signer = _signer(tmp_path)
    sig = signer.sign(b"ok")
    # Corrupt the signature string.
    sig.signature = "AAAAAAAAAAAAAA"
    assert signer.verify(b"ok", sig) is False


def test_file_backend_rotate_generates_new_keypair(tmp_path):
    kms = FileKMSBackend(tmp_path / "kms")
    first = kms.get_key_id()
    second = kms.rotate()
    assert second != first
    # Both verify valid signatures for their own epoch.
    sig2 = kms.sign(b"x", second)
    assert kms.verify(b"x", sig2, second) is True
    # Old key still reachable for historic verification.
    sig1 = kms.sign(b"x", first)
    assert kms.verify(b"x", sig1, first) is True
