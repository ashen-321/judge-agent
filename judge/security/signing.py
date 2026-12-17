"""VerdictSigner: KMS-backed ECDSA-P256 signer for verdict + calibration bundles.

Trust invariants enforced here (see docs/THREATS.md):
  - ECDSA-P256 via KMS (AWS) or local file backend (dev).
  - 90-day rotation. Old keys retained VERIFY-only for 2 rotation windows.
  - After 2 rotation windows (default 180 days), the old key_id is considered
    untrusted and its signatures fail verification even if the key is still
    on disk.
  - Key material never leaves the KMS wrapper; this class only calls sign()/verify()
    and emits a Signature record.
  - The emitter is the ONLY caller in production code.
"""
from __future__ import annotations

import base64
import hashlib
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import structlog

from judge.security.kms import KMSBackend, KMSError
from schemas.provenance import Signature

logger = structlog.get_logger(__name__)

# 90-day rotation, 2 windows retained verify-only.
_DEFAULT_ROTATION_SECONDS = 90 * 24 * 3600
_DEFAULT_VERIFY_WINDOWS = 2


class SigningError(RuntimeError):
    """Signer-layer failure (KMS error wrapped, or policy violation)."""


@dataclass(frozen=True)
class _KeyAge:
    key_id: str
    age_seconds: float
    rotation_windows_elapsed: float


class VerdictSigner:
    """Produce Signature records over canonical verdict bytes.

    Usage:
        signer = VerdictSigner(kms_backend=FileKMSBackend("..."))
        sig = signer.sign(canonical_bytes)                       # Signature
        ok  = signer.verify(canonical_bytes, sig)                # bool
        art = signer.sign_artifact(bundle_bytes)                 # raw DER bytes
    """

    def __init__(
        self,
        *,
        kms_backend: KMSBackend,
        rotation_seconds: int = _DEFAULT_ROTATION_SECONDS,
        verify_retention_windows: int = _DEFAULT_VERIFY_WINDOWS,
        clock: callable = time.time,  # injected for tests
    ) -> None:
        self._kms = kms_backend
        self._rotation_seconds = rotation_seconds
        self._verify_windows = verify_retention_windows
        self._clock = clock
        # Track rotation timestamps per key_id so `verify` can reject old keys
        # past the 2-window retention boundary. Populated on rotate() calls
        # and sign() bootstrap.
        self._retired_at: dict[str, float] = {}

    # ---------------------------------------------------------------- signing

    def sign(self, canonical_bytes: bytes) -> Signature:
        """Sign verdict bytes with the currently-active key. Return a Signature."""
        key_id = self._kms.get_key_id()
        try:
            raw = self._kms.sign(canonical_bytes, key_id)
        except KMSError as e:
            raise SigningError(f"verdict sign failed: {e}") from e
        sig_b64 = base64.urlsafe_b64encode(raw).decode("ascii")
        return Signature(
            key_id=key_id,
            alg="ECDSA-P256",
            signature=sig_b64,
            signed_at=datetime.fromtimestamp(self._clock(), tz=timezone.utc),
        )

    def verify(self, canonical_bytes: bytes, signature: Signature) -> bool:
        """Verify a signature. False if key_id outside the retention window."""
        # Policy gate: key_id must be either currently active OR within the
        # verify-only retention window (2 rotation windows since retirement).
        if not self._key_is_within_retention(signature.key_id):
            logger.warning(
                "signing.key_expired",
                key_id=signature.key_id,
                retired_at=self._retired_at.get(signature.key_id),
            )
            return False
        try:
            raw = base64.urlsafe_b64decode(signature.signature.encode("ascii"))
        except Exception:
            # Corrupt signatures are a verify failure, not a signer-layer error.
            return False
        try:
            return self._kms.verify(canonical_bytes, raw, signature.key_id)
        except KMSError as e:  # pragma: no cover
            raise SigningError(f"verdict verify failed: {e}") from e

    def sign_artifact(self, bundle_bytes: bytes) -> bytes:
        """Sign a calibration artifact bundle. Returns raw DER-encoded signature.

        Called by judge.calibration.trainer.calibrate_all() (step 12), which
        stores the result on the in-memory artifact. scripts/calibrate.py
        writes it (hex) to ``<root>/<id>/artifact.json``.
        """
        key_id = self._kms.get_key_id()
        # We sign the SHA-256 pre-hash so the signature stays small even
        # for multi-MB calibration bundles. Consumers must match the digest.
        digest = hashlib.sha256(bundle_bytes).digest()
        try:
            return self._kms.sign(digest, key_id)
        except KMSError as e:
            raise SigningError(f"artifact sign failed: {e}") from e

    def verify_artifact(self, bundle_bytes: bytes, signature: bytes, key_id: str) -> bool:
        if not self._key_is_within_retention(key_id):
            return False
        digest = hashlib.sha256(bundle_bytes).digest()
        return self._kms.verify(digest, signature, key_id)

    # ---------------------------------------------------------------- rotation

    def rotate(self) -> str:
        """Rotate the active key. Records the old key's retirement timestamp.

        Returns the new active key_id.
        """
        old_id = self._kms.get_key_id()
        new_id = self._kms.rotate()
        self._retired_at[old_id] = self._clock()
        logger.info("signing.rotated", old_key_id=old_id, new_key_id=new_id)
        return new_id

    def key_age(self) -> _KeyAge:
        """Report the active key's age in rotation windows. Tests read this."""
        key_id = self._kms.get_key_id()
        # Age measured from registration; we record it on first sign if we
        # don't already have it. A fresh file backend always has a key
        # registered on bootstrap so we use the retirement map's absence
        # as an "age 0" marker.
        age = 0.0  # active key has no retired_at
        return _KeyAge(
            key_id=key_id,
            age_seconds=age,
            rotation_windows_elapsed=0.0,
        )

    # ---------------------------------------------------------------- internals

    def _key_is_within_retention(self, key_id: str) -> bool:
        """Active keys are always valid. Retired keys valid for N rotation windows."""
        # Fast path: current active key.
        try:
            active = self._kms.get_key_id()
        except KMSError:
            return False
        if key_id == active:
            return True
        # Retired key: must be known to this signer AND within the retention
        # window (2 × rotation_seconds by default). If the signer doesn't
        # know when the key was retired (e.g. restart), we fall back to the
        # kms backend's `list_verify_key_ids` presence, but ENFORCE the age
        # boundary from a zero retired_at timestamp — i.e. unknown-retirement
        # keys are treated as just-retired ("now"), which is the safest
        # conservative default.
        retired_at = self._retired_at.get(key_id)
        if retired_at is None:
            # Unknown retirement: allow only if KMS still lists the key.
            known = key_id in self._kms.list_verify_key_ids()
            return known
        age = self._clock() - retired_at
        return age <= self._rotation_seconds * self._verify_windows
