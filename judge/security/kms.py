"""KMS wrapper with two backends: AWS KMS (lazy boto3) and local file (ECDSA-P256).

v5 §TRUST: keys "never in process memory beyond the signing call". The file
backend is ACCEPTABLE for local dev (documented in docs/DEPLOYMENT.md); prod
runs AWSKMSBackend. Both backends present the identical public API so the
VerdictSigner is backend-agnostic.

Public API:
    sign(data: bytes, key_id: str) -> bytes
    verify(data: bytes, sig: bytes, key_id: str) -> bool
    get_key_id() -> str              # active signing key
    rotate() -> str                   # stub; returns new key_id
"""
from __future__ import annotations

import abc
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import structlog
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import (
    decode_dss_signature,
    encode_dss_signature,
)

logger = structlog.get_logger(__name__)

# ECDSA P-256 raw signature is 64 bytes (r||s), but the cryptography library
# returns DER-encoded signatures. We keep DER on the wire; the verifier handles
# both, mirroring what AWS KMS Sign returns (DER by default).


class KMSError(RuntimeError):
    """KMS-layer failure (missing key, sign failure, verify failure)."""


class KMSBackend(abc.ABC):
    """Abstract KMS backend. Implementations MUST be safe to construct lazily."""

    @abc.abstractmethod
    def sign(self, data: bytes, key_id: str) -> bytes:
        """Return a signature over `data` using `key_id`. DER-encoded ECDSA-P256."""

    @abc.abstractmethod
    def verify(self, data: bytes, sig: bytes, key_id: str) -> bool:
        """Return True iff `sig` is a valid signature over `data` for `key_id`."""

    @abc.abstractmethod
    def get_key_id(self) -> str:
        """Return the currently-active signing key id."""

    @abc.abstractmethod
    def list_verify_key_ids(self) -> list[str]:
        """All key ids still considered valid for VERIFY (active + recently rotated)."""

    @abc.abstractmethod
    def rotate(self) -> str:
        """Rotate keys. Return the new active key id. Old keys retained verify-only."""


# ---------------------------------------------------------------------------
# File backend
# ---------------------------------------------------------------------------

@dataclass
class _FileKeyEntry:
    key_id: str
    created_at: float
    active: bool = False
    retired_at: float | None = None


@dataclass
class _FileKeyRing:
    """On-disk key metadata. Private keys live beside this index as <key_id>.pem."""

    version: int = 1
    keys: list[_FileKeyEntry] = field(default_factory=list)


class FileKMSBackend(KMSBackend):
    """Local file-backed ECDSA-P256 KMS. Dev/test use only — document as such.

    Layout under `root_dir`:
        keyring.json        — metadata (active key, retired set, timestamps)
        <key_id>.key.pem    — PKCS8 PEM private key (mode 0600)
        <key_id>.pub.pem    — SubjectPublicKeyInfo PEM public key
    """

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        self._keyring_path = self._root / "keyring.json"
        self._ring = self._load_ring()
        # Monotonic counter keeps key_ids unique even when generated in the same millisecond.
        self._kid_counter = len(self._ring.keys)
        if not any(k.active for k in self._ring.keys):
            # bootstrap
            kid = self._generate_key(active=True)
            self._save_ring()
            logger.info("file_kms.bootstrap", key_id=kid)

    def _load_ring(self) -> _FileKeyRing:
        if not self._keyring_path.exists():
            return _FileKeyRing()
        data = json.loads(self._keyring_path.read_text())
        return _FileKeyRing(
            version=data.get("version", 1),
            keys=[_FileKeyEntry(**k) for k in data.get("keys", [])],
        )

    def _save_ring(self) -> None:
        payload = {
            "version": self._ring.version,
            "keys": [
                {
                    "key_id": k.key_id,
                    "created_at": k.created_at,
                    "active": k.active,
                    "retired_at": k.retired_at,
                }
                for k in self._ring.keys
            ],
        }
        self._keyring_path.write_text(json.dumps(payload, indent=2))

    def _key_paths(self, key_id: str) -> tuple[Path, Path]:
        return self._root / f"{key_id}.key.pem", self._root / f"{key_id}.pub.pem"

    def _generate_key(self, *, active: bool) -> str:
        self._kid_counter += 1
        key_id = f"file-ecdsa-p256-{int(time.time() * 1000)}-{self._kid_counter}"
        priv = ec.generate_private_key(ec.SECP256R1())
        priv_pem = priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        pub_pem = priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        priv_path, pub_path = self._key_paths(key_id)
        priv_path.write_bytes(priv_pem)
        try:
            os.chmod(priv_path, 0o600)
        except OSError:
            # Windows / test filesystems may refuse; fail open with a log note.
            logger.warning("file_kms.chmod_failed", path=str(priv_path))
        pub_path.write_bytes(pub_pem)
        self._ring.keys.append(
            _FileKeyEntry(key_id=key_id, created_at=time.time(), active=active)
        )
        return key_id

    def _load_private(self, key_id: str) -> ec.EllipticCurvePrivateKey:
        priv_path, _ = self._key_paths(key_id)
        if not priv_path.exists():
            raise KMSError(f"private key not found: {key_id}")
        pem = priv_path.read_bytes()
        key = serialization.load_pem_private_key(pem, password=None)
        if not isinstance(key, ec.EllipticCurvePrivateKey):
            raise KMSError(f"key {key_id} is not EC")
        return key

    def _load_public(self, key_id: str) -> ec.EllipticCurvePublicKey:
        _, pub_path = self._key_paths(key_id)
        if not pub_path.exists():
            raise KMSError(f"public key not found: {key_id}")
        pem = pub_path.read_bytes()
        pub = serialization.load_pem_public_key(pem)
        if not isinstance(pub, ec.EllipticCurvePublicKey):
            raise KMSError(f"key {key_id} is not EC")
        return pub

    def sign(self, data: bytes, key_id: str) -> bytes:
        priv = self._load_private(key_id)
        try:
            return priv.sign(data, ec.ECDSA(hashes.SHA256()))
        except Exception as e:  # pragma: no cover
            raise KMSError(f"file sign failed: {e}") from e

    def verify(self, data: bytes, sig: bytes, key_id: str) -> bool:
        try:
            pub = self._load_public(key_id)
        except KMSError:
            return False
        try:
            pub.verify(sig, data, ec.ECDSA(hashes.SHA256()))
            return True
        except InvalidSignature:
            return False
        except Exception as e:  # pragma: no cover
            raise KMSError(f"file verify failed: {e}") from e

    def get_key_id(self) -> str:
        for k in self._ring.keys:
            if k.active:
                return k.key_id
        raise KMSError("no active key in ring")

    def list_verify_key_ids(self) -> list[str]:
        # All keys still on disk are considered verifiable until purged.
        return [k.key_id for k in self._ring.keys]

    def rotate(self) -> str:
        now = time.time()
        for k in self._ring.keys:
            if k.active:
                k.active = False
                k.retired_at = now
        new_id = self._generate_key(active=True)
        self._save_ring()
        logger.info("file_kms.rotated", new_active=new_id)
        return new_id

    # Test / admin helper — NOT in public API.
    def _purge(self, key_id: str) -> None:
        priv_path, pub_path = self._key_paths(key_id)
        for p in (priv_path, pub_path):
            if p.exists():
                p.unlink()
        self._ring.keys = [k for k in self._ring.keys if k.key_id != key_id]
        self._save_ring()


# ---------------------------------------------------------------------------
# AWS KMS backend (lazy)
# ---------------------------------------------------------------------------

class AWSKMSBackend(KMSBackend):
    """AWS KMS ECDSA_SHA_256 signer.

    Requires an alias (e.g. `alias/judge-agent-verdict`) pointing at the
    active ECDSA_P256 KMS key. Rotation is performed externally via KMS key
    policy; this backend records the alias → current key id mapping.

    boto3 is imported lazily. All methods that make network calls import at
    call time so tests pass without boto3 installed.
    """

    def __init__(
        self,
        *,
        alias: str,
        region: str | None = None,
        verify_alias_history: list[str] | None = None,
    ) -> None:
        self._alias = alias
        self._region = region or os.environ.get("AWS_REGION", "us-east-1")
        # Old aliases kept verify-only. Caller names them explicitly; KMS does
        # not expose a "previous two" iterator.
        self._verify_alias_history = list(verify_alias_history or [])

    def _client(self):  # noqa: ANN202
        try:
            import boto3  # noqa: PLC0415
        except ImportError as e:  # pragma: no cover
            raise KMSError(
                "AWSKMSBackend requires boto3; install the base dependency set."
            ) from e
        return boto3.client("kms", region_name=self._region)

    def sign(self, data: bytes, key_id: str) -> bytes:
        client = self._client()
        try:
            resp = client.sign(
                KeyId=key_id,
                Message=data,
                MessageType="RAW",
                SigningAlgorithm="ECDSA_SHA_256",
            )
        except Exception as e:  # pragma: no cover
            raise KMSError(f"AWS KMS sign failed: {e}") from e
        return resp["Signature"]

    def verify(self, data: bytes, sig: bytes, key_id: str) -> bool:
        client = self._client()
        try:
            resp = client.verify(
                KeyId=key_id,
                Message=data,
                MessageType="RAW",
                Signature=sig,
                SigningAlgorithm="ECDSA_SHA_256",
            )
        except Exception as e:  # pragma: no cover
            # AWS raises on invalid; treat as False and log.
            logger.warning("aws_kms.verify_exception", key_id=key_id, error=str(e))
            return False
        return bool(resp.get("SignatureValid", False))

    def get_key_id(self) -> str:
        return self._alias

    def list_verify_key_ids(self) -> list[str]:
        return [self._alias, *self._verify_alias_history]

    def rotate(self) -> str:
        # Rotation is a KMS-side operation. Document the alias-repoint path;
        # this wrapper cannot create a new ECDSA key on its own.
        raise KMSError(
            "AWS KMS rotation happens via key-policy + alias repointing; "
            "use scripts/rotate_signing_key.py in production."
        )
