"""Smoke test for scripts.doctor.

The doctor wraps every check in try/except so it should NEVER raise. Assert:
  1. `run_all()` returns a list of Check records covering all categories.
  2. Every record has valid status / category.
  3. `exit_code()` maps statuses correctly.
  4. JSON output is parseable.
"""
from __future__ import annotations

import json
import subprocess
import sys

from scripts.doctor import (
    CATEGORIES,
    FAIL,
    PASS,
    SKIP,
    WARN,
    Check,
    exit_code,
    run_all,
)


def test_run_all_returns_records_in_every_category():
    results = run_all(CATEGORIES, probe_network=False)
    assert len(results) >= 20, "expected at least 20 checks total"
    found_categories = {r.category for r in results}
    assert found_categories == set(CATEGORIES)


def test_every_check_has_valid_fields():
    results = run_all(CATEGORIES, probe_network=False)
    for r in results:
        assert isinstance(r, Check)
        assert r.status in {PASS, WARN, FAIL, SKIP}
        assert r.category in CATEGORIES
        assert r.name, f"empty name on {r}"


def test_exit_code_priority():
    pf = Check(name="a", category="config", status=PASS)
    pw = Check(name="b", category="config", status=WARN)
    pfa = Check(name="c", category="config", status=FAIL)
    ps = Check(name="d", category="config", status=SKIP)
    assert exit_code([pf, ps]) == 0
    assert exit_code([pf, pw]) == 2
    assert exit_code([pf, pw, pfa]) == 1  # FAIL wins over WARN


def test_category_filter_config_only():
    results = run_all(("config",), probe_network=False)
    assert all(r.category == "config" for r in results)
    # Config never runs the MCP wiring / wiring dryrun.
    names = {r.name for r in results}
    assert "mcp.wiring_dryrun" not in names
    assert "config.default_yaml" in names


def test_cli_json_output_parses():
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.doctor", "--json", "--category", "config"],
        capture_output=True,
        text=True,
        check=False,
    )
    # Any non-crash exit code (0, 1, 2) is acceptable — depends on local env.
    assert proc.returncode in (0, 1, 2), f"stderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert "checks" in payload and "summary" in payload
    assert payload["probe_network"] is False
    assert all(c["category"] == "config" for c in payload["checks"])


def test_calibration_check_uses_loader_root(monkeypatch, tmp_path):
    """doctor reads $JUDGE_CALIBRATION_ROOT/<id>/artifact.json like the loader."""
    from pathlib import Path

    from scripts.doctor import _c_calibration_bundle

    repo_cal = Path(__file__).resolve().parents[2] / "calibration"
    monkeypatch.setenv("JUDGE_CALIBRATION_ROOT", str(repo_cal))
    monkeypatch.setenv("JUDGE_CALIBRATION_ID", "default-v0")
    status, detail, _ = _c_calibration_bundle()
    assert status == WARN and "unsigned" in detail  # found, but dev-only

    monkeypatch.setenv("JUDGE_CALIBRATION_ROOT", str(tmp_path))
    status, detail, _ = _c_calibration_bundle()
    assert status == FAIL and "artifact.json" in detail

    (tmp_path / "default-v0").mkdir()
    (tmp_path / "default-v0" / "artifact.json").write_text('{"calibration_set_id": "x"}')
    status, detail, _ = _c_calibration_bundle()
    assert status == FAIL and "invalid" in detail
