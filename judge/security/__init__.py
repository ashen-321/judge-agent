"""Security subsystem: KMS-backed signing, PII/secret redaction.

v5 §TRUST: signing keys live in KMS (AWS or local file backend for dev).
Rotation 90 days; old keys verify-only for 2 rotation windows. The emitter
is the ONLY caller of signing.VerdictSigner.
"""
from judge.security.kms import AWSKMSBackend, FileKMSBackend, KMSBackend
from judge.security.redaction import RedactionReport, Redactor
from judge.security.signing import VerdictSigner

__all__ = [
    "AWSKMSBackend",
    "FileKMSBackend",
    "KMSBackend",
    "Redactor",
    "RedactionReport",
    "VerdictSigner",
]
