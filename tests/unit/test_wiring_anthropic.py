from __future__ import annotations

import os
from pathlib import Path

import pytest

from judge import wiring_anthropic as wa


@pytest.fixture
def repo_calibration_root() -> Path:
    return Path(__file__).resolve().parents[2] / "calibration"


def test_describe_wiring_no_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JUDGE_CALIBRATION_ID", raising=False)
    wa._state.clear()
    wa._state.update({"bundle": None, "provider_id": None})
    info = wa.describe_wiring()
    assert info["wiring"] == "anthropic_v0"
    assert info["calibration_id"] is None
    assert info["verifiers"] == ["logical"]


def test_factory_loads_bundle(
    monkeypatch: pytest.MonkeyPatch, repo_calibration_root: Path
) -> None:
    monkeypatch.setenv("JUDGE_CALIBRATION_ID", "default-v0")
    monkeypatch.setenv("JUDGE_CALIBRATION_ROOT", str(repo_calibration_root))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
    wa.make_judge_runner()
    info = wa.describe_wiring()
    assert info["calibration_id"] == "default-v0"


def test_heuristic_probs_non_uniform() -> None:
    probs = wa._heuristic_probs(0.15)
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    # At s=0.15 the LIKELY_FLAWED anchor should dominate.
    from schemas.verdict import VerdictLabel

    assert probs[VerdictLabel.LIKELY_FLAWED] > probs[VerdictLabel.TRUSTWORTHY]
    # Non-uniform — i.e., not all 0.25.
    assert max(probs.values()) > 0.3


def test_label_from_score_boundaries() -> None:
    from schemas.verdict import VerdictLabel

    assert wa._label_from_score(0.1, 0.35, 0.65) == VerdictLabel.LIKELY_FLAWED
    assert wa._label_from_score(0.9, 0.35, 0.65) == VerdictLabel.TRUSTWORTHY
    assert wa._label_from_score(0.55, 0.35, 0.65) == VerdictLabel.CONDITIONALLY_TRUSTWORTHY
    assert wa._label_from_score(0.40, 0.35, 0.65) == VerdictLabel.UNVERIFIED


def test_verdict_head_no_bundle() -> None:
    infer = wa._make_verdict_head(None)
    core, abst = infer([], {})
    assert core is None
    assert abst.reason is not None
    assert abst.reason.value == "calibration_missing"


def test_verdict_head_empty_axes(repo_calibration_root: Path) -> None:
    from judge.calibration.loader import load_bundle

    bundle = load_bundle("default-v0", root=repo_calibration_root)
    infer = wa._make_verdict_head(bundle)
    core, abst = infer([], {})
    assert core is None
    assert abst.reason is not None
    assert abst.reason.value == "low_effective_channels"


def test_verdict_head_with_axes(repo_calibration_root: Path) -> None:
    from judge.calibration.loader import load_bundle
    from schemas.verdict import AxisScore

    bundle = load_bundle("default-v0", root=repo_calibration_root)
    infer = wa._make_verdict_head(bundle)
    axes = [
        AxisScore(
            axis="logical",
            score=0.8,
            uncertainty=0.3,
            reliability_prior=0.7,
            interval=None,
            components=[],
        )
    ]
    core, abst = infer(axes, {})
    assert core is not None
    assert abst.reason is None
    assert core.label.value in {"Trustworthy", "Conditionally_Trustworthy"}
    # Label probabilities must be non-uniform.
    probs = list(core.label_probabilities.values())
    assert max(probs) > 0.3
    assert abs(sum(probs) - 1.0) < 1e-6
