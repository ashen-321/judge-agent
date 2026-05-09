"""Redaction tests: obvious secrets redacted, pre-redaction hash stable, side table."""
from __future__ import annotations

import hashlib

import pytest

from judge.security.redaction import Redactor, TenantSideTable


pytestmark = pytest.mark.unit


def test_openai_key_redacted():
    r = Redactor()
    text = "the key is sk-abc123DEF456ghi789jkl012"
    out, report = r.scrub_for_disclosure(text)
    assert "sk-abc123" not in out
    assert "openai_api_key" in report.redacted_categories


def test_anthropic_key_redacted():
    r = Redactor()
    text = "ANTHROPIC_KEY = sk-ant-abc123ABC-456def_789_xyz"
    out, report = r.scrub_for_disclosure(text)
    assert "sk-ant-" not in out
    assert "anthropic_api_key" in report.redacted_categories


def test_aws_access_key_redacted():
    r = Redactor()
    text = "use AKIAIOSFODNN7EXAMPLE"
    out, report = r.scrub_for_disclosure(text)
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    assert "aws_access_key_id" in report.redacted_categories


def test_email_redacted():
    r = Redactor()
    text = "contact alice@example.com for more"
    out, _ = r.scrub_for_disclosure(text)
    assert "alice@example.com" not in out


def test_phone_and_ssn_redacted():
    r = Redactor()
    text = "call (555) 123-4567 or SSN 123-45-6789"
    out, report = r.scrub_for_disclosure(text)
    assert "555" not in out or "[REDACTED" in out
    assert "123-45-6789" not in out
    assert "ssn" in report.redacted_categories


def test_private_key_block_redacted():
    r = Redactor()
    text = """-----BEGIN RSA PRIVATE KEY-----
ABCDEF1234
GHIJKL9999
-----END RSA PRIVATE KEY-----"""
    out, report = r.scrub_for_disclosure(text)
    assert "ABCDEF1234" not in out
    assert "private_key_block" in report.redacted_categories


def test_keyword_secret_sweep():
    r = Redactor()
    text = 'password: "hunter2mySuperSecret"'
    out, report = r.scrub_for_disclosure(text)
    assert "hunter2mySuperSecret" not in out
    assert "keyword_secret" in report.redacted_categories


def test_non_secret_prose_untouched():
    r = Redactor()
    text = "The proof proceeds by induction on n; the base case is n=1."
    out, report = r.scrub_for_disclosure(text)
    assert out == text
    assert report.redacted_categories == ()


def test_pre_redaction_hash_matches_sha256():
    r = Redactor()
    artifact = b"some untouched artifact"
    # No side table required for ingest hash check.
    redacted, report = r.ingest(
        tenant_id="tnt-1", submission_id="sub-1", artifact_bytes=artifact
    )
    expected = hashlib.sha256(artifact).hexdigest()
    assert report.pre_redaction_hash == expected


def test_ingest_writes_side_table_and_lookup_works(tmp_path):
    side = TenantSideTable(tmp_path)
    r = Redactor(side_table=side)
    artifact = b"the user's token is sk-abc123DEFghi456jkl789xyz"
    redacted, report = r.ingest(
        tenant_id="tnt-1", submission_id="sub-1", artifact_bytes=artifact
    )
    entry = side.lookup(tenant_id="tnt-1", submission_id="sub-1", require_tenant="tnt-1")
    assert entry is not None
    assert entry.pre_redaction_hash == report.pre_redaction_hash
    # Redacted output strips secret.
    assert b"sk-abc123" not in redacted


def test_cross_tenant_lookup_rejected(tmp_path):
    side = TenantSideTable(tmp_path)
    r = Redactor(side_table=side)
    r.ingest(tenant_id="tnt-a", submission_id="sub-a", artifact_bytes=b"data")
    with pytest.raises(PermissionError):
        side.lookup(
            tenant_id="tnt-a", submission_id="sub-a", require_tenant="tnt-b"
        )


def test_non_utf8_bytes_returns_unchanged():
    r = Redactor()
    artifact = b"\xff\xfe\xfa\x00binary"
    redacted, report = r.ingest(
        tenant_id="t", submission_id="s", artifact_bytes=artifact
    )
    assert redacted == artifact
    # Hash still computed.
    assert len(report.pre_redaction_hash) == 64


def test_ingest_report_lists_categories_sorted():
    r = Redactor()
    artifact = b"email alice@example.com key sk-abc123DEF456ghi789jkl"
    _, report = r.ingest(
        tenant_id="t", submission_id="s", artifact_bytes=artifact
    )
    assert list(report.redacted_categories) == sorted(report.redacted_categories)
    assert "email" in report.redacted_categories
    assert "openai_api_key" in report.redacted_categories
