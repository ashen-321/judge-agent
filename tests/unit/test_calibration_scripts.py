"""scripts/calibrate.py -> loader layout, and scripts/rollout_calibration.py
against judge.calibration.rollout."""
from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from judge.calibration.loader import load_bundle
from judge.calibration.trainer import CalibrationInvariantError
from scripts import calibrate, rollout_calibration
from tests.unit.test_calibration_trainer import _synthetic_dataset

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[2]


def _write_raw(raw_dir: Path, items) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with (raw_dir / "items.jsonl").open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(dataclasses.asdict(it)) + "\n")
    return raw_dir


def _calibrate(tmp_path: Path, root: Path, seed: int) -> list[str]:
    items = _synthetic_dataset(600, seed=seed)
    for it in items:  # distinct inputs -> distinct calibration_set_id
        it.item_id = f"s{seed}-{it.item_id}"
    raw = _write_raw(tmp_path / f"raw-{seed}", items)
    argv = ["--raw", str(raw), "--out", str(root), "--nli-revision", "rev-pinned-0"]
    assert calibrate.main(argv) == 0
    ids = [p.parent.name for p in root.glob("*/artifact.json")]
    return ids


@pytest.fixture(scope="module")
def calibrated_root(tmp_path_factory) -> tuple[Path, list[str]]:
    """Two signed artifacts produced by scripts.calibrate under one root."""
    tmp = tmp_path_factory.mktemp("cal")
    root = tmp / "calibration"
    _calibrate(tmp, root, seed=42)
    ids = _calibrate(tmp, root, seed=7)
    assert len(ids) == 2
    return root, ids


# --- scripts/calibrate.py --------------------------------------------------


def test_calibrate_writes_loader_layout(calibrated_root) -> None:
    root, ids = calibrated_root
    assert not list(root.glob("calibration_bundle.bin"))
    assert (root / "keys" / "keyring.json").exists()
    for cid in ids:
        bundle = load_bundle(cid, root=root)
        assert bundle is not None
        assert bundle.calibration_set_id == cid
        assert bundle.signed
        assert 0.0 <= bundle.thresholds["tau_reject"] < bundle.thresholds["tau_accept"] <= 1.0


def test_calibrate_gate_failure_raises_and_writes_no_artifact(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    items = _synthetic_dataset(400, seed=9)
    for it in items:  # label-independent of the features: head cannot learn
        it.label = int(rng.integers(0, 4))
    raw = _write_raw(tmp_path / "raw", items)
    out = tmp_path / "out"
    with pytest.raises(CalibrationInvariantError):
        calibrate.main(["--raw", str(raw), "--out", str(out), "--nli-revision", "rev-pinned-0"])
    assert not list(out.glob("*/artifact.json"))


def test_calibrate_without_nli_revision_fails_gate(tmp_path: Path) -> None:
    raw = _write_raw(tmp_path / "raw", _synthetic_dataset(600, seed=42))
    out = tmp_path / "out"
    with pytest.raises(CalibrationInvariantError, match="C.9.4"):
        calibrate.main(["--raw", str(raw), "--out", str(out)])
    assert not list(out.glob("*/artifact.json"))


def test_calibrate_profile_flag_removed(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        calibrate.main(["--raw", str(tmp_path), "--out", str(tmp_path), "--profile", "x"])


def test_default_yaml_calibration_root_matches_loader() -> None:
    cfg = yaml.safe_load((_REPO / "config" / "default.yaml").read_text())
    assert Path(cfg["calibration"]["root"]) == Path("./calibration")


# --- scripts/rollout_calibration.py ---------------------------------------


def _rollout(root: Path, *args: str, capsys) -> tuple[int, dict]:
    rc = rollout_calibration.main([*args, "--root", str(root)])
    out = capsys.readouterr().out  # structlog may log to stdout first
    return rc, json.loads(out[out.index("{\n") :])


def test_rollout_new_then_rollback(calibrated_root, tmp_path: Path, capsys) -> None:
    src, (first, second) = calibrated_root
    root = tmp_path / "calibration"
    shutil.copytree(src, root)

    rc, rep = _rollout(root, "--new", first, capsys=capsys)
    assert rc == 0, rep
    assert rep["ok"] and rep["report"]["promoted"]
    assert rep["report"]["pre_reload"]["signature_ok"]

    rc, rep = _rollout(root, "--new", second, "--canary-window", "15m", capsys=capsys)
    assert rc == 0, rep
    assert rep["report"]["prev_artifact_id"] == first
    state = json.loads((root / "rollout_state.json").read_text())
    assert state["active_id"] == second and state["prev_id"] == first

    rc, rep = _rollout(root, "--rollback", capsys=capsys)
    assert rc == 0, rep
    assert rep["active_id"] == first
    assert json.loads((root / "rollout_state.json").read_text())["active_id"] == first

    # Nothing left to roll back to.
    rc, rep = _rollout(root, "--rollback", capsys=capsys)
    assert rc == 1 and not rep["ok"]


def test_rollout_dry_run_writes_no_state(calibrated_root, tmp_path: Path, capsys) -> None:
    src, (first, _) = calibrated_root
    root = tmp_path / "calibration"
    shutil.copytree(src, root)
    rc, rep = _rollout(root, "--new", first, "--dry-run", capsys=capsys)
    assert rc == 0 and rep["dry_run"]
    assert not (root / "rollout_state.json").exists()


def test_rollout_rejects_unsigned_artifact(tmp_path: Path, capsys) -> None:
    root = tmp_path / "calibration"
    shutil.copytree(_REPO / "calibration" / "default-v0", root / "default-v0")
    rc, rep = _rollout(root, "--new", "default-v0", capsys=capsys)
    assert rc == 1
    assert "SignatureMismatchError" in rep["reason"]
    assert not (root / "keys").exists()  # no keyring bootstrapped


def test_rollout_rejects_tampered_artifact(calibrated_root, tmp_path: Path, capsys) -> None:
    src, (first, _) = calibrated_root
    root = tmp_path / "calibration"
    shutil.copytree(src, root)
    path = root / first / "artifact.json"
    raw = json.loads(path.read_text())
    raw["thresholds"]["tau_accept"] = 0.01
    path.write_text(json.dumps(raw))
    rc, rep = _rollout(root, "--new", first, capsys=capsys)
    assert rc == 1
    assert "SignatureMismatchError" in rep["reason"]
    assert not (root / "rollout_state.json").exists()


def test_rollout_missing_artifact(tmp_path: Path, capsys) -> None:
    rc, rep = _rollout(tmp_path, "--new", "nope", capsys=capsys)
    assert rc == 1 and "artifact not found" in rep["reason"]


def test_rollback_without_state_is_a_clean_failure(tmp_path: Path, capsys) -> None:
    rc, rep = _rollout(tmp_path, "--rollback", capsys=capsys)
    assert rc == 1 and not rep["ok"]
