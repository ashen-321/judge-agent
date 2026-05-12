from __future__ import annotations

import json
from pathlib import Path

import pytest

from judge.calibration.loader import (
    CalibrationBundleError,
    describe_bundle,
    load_bundle,
)


def _write(root: Path, bundle_id: str, payload: dict) -> Path:
    d = root / bundle_id
    d.mkdir(parents=True, exist_ok=True)
    path = d / "artifact.json"
    path.write_text(json.dumps(payload))
    return path


def test_none_id_returns_none(tmp_path: Path) -> None:
    assert load_bundle(None, root=tmp_path) is None
    assert load_bundle("", root=tmp_path) is None


def test_missing_bundle_returns_none(tmp_path: Path) -> None:
    assert load_bundle("nope", root=tmp_path) is None


def test_valid_bundle(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "v0",
        {
            "calibration_set_id": "v0",
            "thresholds": {"tau_reject": 0.3, "tau_accept": 0.7},
            "reliability_priors": {"internal": 0.7},
        },
    )
    b = load_bundle("v0", root=tmp_path)
    assert b is not None
    assert b.calibration_set_id == "v0"
    assert b.thresholds["tau_reject"] == 0.3
    assert b.thresholds["tau_accept"] == 0.7
    assert b.reliability_priors["internal"] == 0.7
    assert b.signed is False
    assert describe_bundle(b)["calibration_id"] == "v0"


def test_malformed_json_raises(tmp_path: Path) -> None:
    d = tmp_path / "bad"
    d.mkdir()
    (d / "artifact.json").write_text("{not json")
    with pytest.raises(CalibrationBundleError):
        load_bundle("bad", root=tmp_path)


def test_missing_top_key_raises(tmp_path: Path) -> None:
    _write(tmp_path, "v0", {"thresholds": {}, "reliability_priors": {}})
    with pytest.raises(CalibrationBundleError):
        load_bundle("v0", root=tmp_path)


def test_missing_threshold_key_raises(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "v0",
        {
            "calibration_set_id": "v0",
            "thresholds": {"tau_reject": 0.3},
            "reliability_priors": {},
        },
    )
    with pytest.raises(CalibrationBundleError):
        load_bundle("v0", root=tmp_path)


def test_id_mismatch_warns_but_loads(tmp_path: Path, caplog) -> None:
    _write(
        tmp_path,
        "v0",
        {
            "calibration_set_id": "other",
            "thresholds": {"tau_reject": 0.3, "tau_accept": 0.7},
            "reliability_priors": {},
        },
    )
    with caplog.at_level("WARNING"):
        b = load_bundle("v0", root=tmp_path)
    assert b is not None
    assert b.calibration_set_id == "other"
    assert any("id_mismatch" in r.message for r in caplog.records)


def test_describe_bundle_none() -> None:
    assert describe_bundle(None) == {
        "calibration_id": None,
        "signed": False,
        "thresholds": None,
    }


def test_shipped_default_bundle_loads() -> None:
    root = Path(__file__).resolve().parents[2] / "calibration"
    b = load_bundle("default-v0", root=root)
    assert b is not None
    assert b.calibration_set_id == "default-v0"
    assert "tau_reject" in b.thresholds
    assert "tau_accept" in b.thresholds
