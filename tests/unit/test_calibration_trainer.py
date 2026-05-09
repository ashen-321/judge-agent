"""Tests for judge.calibration.trainer (end-to-end calibration pipeline)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pytest

from judge.calibration import CalibrationArtifact
from judge.calibration.trainer import (
    CalibrationConfig,
    CalibrationInvariantError,
    CalibrationItem,
    _canonical_bytes,
    _compute_calibration_set_id,
    _feature_schema_hash,
    build_feature_matrix,
    calibrate_all,
    fit_reliability_priors,
    learn_abstention_thresholds,
    learn_hard_gates,
    learn_nli_tau,
    learn_sem_ent_abstain,
    stratified_split,
)


pytestmark = pytest.mark.unit


AXES = (
    "logical",
    "math",
    "grounding",
    "novelty",
    "feasibility",
    "fragility",
    "reproducibility",
    "risk",
)


@dataclass
class _MockKMS:
    _key_id: str = "mock-key-1"

    def get_key_id(self) -> str:
        return self._key_id


class _MockSigner:
    """Produces deterministic mock signatures; satisfies the trainer's
    minimal interface ``sign_artifact(bundle_bytes) -> bytes`` +
    ``_kms.get_key_id()``.
    """

    def __init__(self) -> None:
        self._kms = _MockKMS()

    def sign_artifact(self, bundle_bytes: bytes) -> bytes:
        return hashlib.sha256(b"sig:" + bundle_bytes).digest()


def _make_item(
    idx: int,
    rng: np.random.Generator,
    *,
    label: int,
    load_bucket: str = "A",
    source_type: str = "peer_reviewed",
    attribution_correct: bool | None = True,
) -> CalibrationItem:
    # Label-correlated axis scores: logical trends up with label.
    base_logical = 0.1 + 0.25 * label + rng.normal(0, 0.05)
    axes = {k: float(np.clip(rng.random(), 0, 1)) for k in AXES}
    axes["logical"] = float(np.clip(base_logical, 0, 1))
    # Strong math correlation too.
    axes["math"] = float(np.clip(0.2 + 0.2 * label + rng.normal(0, 0.04), 0, 1))
    u = {k: float(rng.random() * 0.2) for k in AXES}
    r = {k: float(rng.random()) for k in AXES}
    return CalibrationItem(
        item_id=f"item-{idx:04d}",
        axes=axes,
        uncertainties=u,
        reliability_priors=r,
        S_lambda=float(label) / 3.0 + float(rng.normal(0, 0.05)),
        N_eff=float(rng.random() * 5 + 2),
        semantic_entropy_norm=float(rng.random() * 0.5),
        ood_flag=False,
        jury_agreement=float(rng.random()),
        label=label,
        true_S=float(np.clip(label / 3.0 + rng.normal(0, 0.05), 0, 1)),
        axis_load_bucket=load_bucket,
        source_type=source_type,
        attribution_correct=attribution_correct,
    )


def _synthetic_dataset(n: int, seed: int = 0) -> list[CalibrationItem]:
    rng = np.random.default_rng(seed)
    items: list[CalibrationItem] = []
    for i in range(n):
        label = int(i % 4)  # balanced across 4 classes
        bucket = chr(ord("A") + (i % 3))
        items.append(_make_item(i, rng, label=label, load_bucket=bucket))
    return items


# --- Split & helpers ------------------------------------------------------


def test_stratified_split_sums():
    items = _synthetic_dataset(200, seed=1)
    fit, val, cp = stratified_split(items, fractions=(0.70, 0.15, 0.15), seed=7)
    assert len(fit) + len(val) + len(cp) == len(items)
    # No item appears in more than one split.
    ids = {x.item_id for x in fit}
    assert ids.isdisjoint({x.item_id for x in val})
    assert ids.isdisjoint({x.item_id for x in cp})


def test_stratified_split_fraction_roundtrip():
    items = _synthetic_dataset(500, seed=2)
    fit, val, cp = stratified_split(items, fractions=(0.70, 0.15, 0.15), seed=7)
    assert abs(len(fit) / len(items) - 0.70) < 0.05
    assert abs(len(val) / len(items) - 0.15) < 0.05


def test_build_feature_matrix_shape_and_schema_hash():
    items = _synthetic_dataset(50, seed=2)
    X, y = build_feature_matrix(items)
    # AXES_ORDER gives 8 axes * 3 (s, u, r) + 5 extras = 29
    assert X.shape == (50, 29)
    assert y.shape == (50,)
    h1 = _feature_schema_hash()
    h2 = _feature_schema_hash()
    assert h1 == h2  # deterministic
    assert len(h1) == 64


def test_calibration_set_id_deterministic_on_inputs():
    items = _synthetic_dataset(30, seed=11)
    id_a = _compute_calibration_set_id(items, "v1")
    id_b = _compute_calibration_set_id(items, "v1")
    assert id_a == id_b
    # Changing code_version changes id.
    id_c = _compute_calibration_set_id(items, "v2")
    assert id_c != id_a


def test_reliability_priors_laplace():
    items = [
        _make_item(i, np.random.default_rng(i), label=i % 4, source_type="peer_reviewed",
                    attribution_correct=True)
        for i in range(10)
    ]
    priors = fit_reliability_priors(items)
    # Laplace on 10/10 -> (10+1)/(10+2) == 11/12 ~= 0.917
    assert priors.peer_reviewed == pytest.approx(11 / 12, abs=1e-9)


def test_learn_hard_gates_recovers_signal():
    rng = np.random.default_rng(0)
    items = [
        _make_item(i, rng, label=(i % 4)) for i in range(400)
    ]
    gates = learn_hard_gates(items, c_fr=1.0, c_fa=5.0)
    for axis in ("logical", "math", "risk"):
        assert axis in gates
        assert 0.0 <= gates[axis] <= 1.0


def test_learn_abstention_thresholds_ordered():
    rng = np.random.default_rng(7)
    probs = rng.dirichlet(np.ones(4), size=200)
    labels = rng.integers(0, 4, size=200)
    tau_r, tau_a = learn_abstention_thresholds(probs, labels)
    assert tau_r < tau_a


def test_learn_nli_tau_f1_sweep():
    rng = np.random.default_rng(4)
    # Entailment pairs score high; non-entailment pairs score low.
    gold_pos = rng.uniform(0.7, 1.0, size=60)
    gold_neg = rng.uniform(0.0, 0.3, size=60)
    scores = np.concatenate([gold_pos, gold_neg])
    labels = np.concatenate([np.ones(60), np.zeros(60)])
    tau = learn_nli_tau(scores, labels)
    assert 0.3 <= tau <= 0.7


def test_learn_sem_ent_abstain_sweep():
    rng = np.random.default_rng(5)
    # Low entropy + correct; high entropy + wrong -> abstention threshold mid-range.
    low = rng.uniform(0.0, 0.4, size=50)
    high = rng.uniform(0.6, 1.0, size=50)
    labels_low = np.ones(50)  # all correct
    labels_high = np.zeros(50)  # all wrong
    ent = np.concatenate([low, high])
    lab = np.concatenate([labels_low, labels_high])
    thr = learn_sem_ent_abstain(ent, lab, c_fr=1.0, c_fa=5.0)
    assert 0.3 <= thr <= 0.7


# --- End-to-end pipeline -------------------------------------------------


def test_full_pipeline_produces_signed_artifact():
    """On a moderately well-behaved synthetic set the pipeline should
    complete, pass release-gate invariants, and emit a signed artifact.
    """
    items = _synthetic_dataset(600, seed=42)
    cfg = CalibrationConfig(
        code_version="unit-test-v0",
        nli_revision="rev-pinned-0",
    )
    signer = _MockSigner()
    out = calibrate_all(items, signer, cfg)

    # Artifact is populated.
    art = out.artifact
    assert art.calibration_set_id
    assert art.code_version == "unit-test-v0"
    assert art.nli_revision == "rev-pinned-0"
    assert art.aggregator_kind == "ess"  # synthetic is below DS n_cal threshold
    assert art.is_signed()
    assert art.signing_key_id == "mock-key-1"
    assert art.signature_bytes  # non-empty

    # Thresholds are in sane ranges and tau_reject < tau_accept.
    thr = art.thresholds
    assert 0.0 <= thr.tau_reject < thr.tau_accept <= 1.0
    assert 0.0 < thr.gate_logical < 1.0
    assert 0.0 < thr.gate_math < 1.0
    assert 0.0 < thr.gate_risk < 1.0

    # Conformal tables populated at every alpha.
    for alpha in (0.05, 0.10, 0.15, 0.20):
        assert alpha in art.conformal_q_hat.regression_q_hat
        assert alpha in art.conformal_q_hat.aps_q_hat
        assert alpha in art.conformal_q_hat.raps_q_hat

    # Release gate reports & metadata.
    assert out.release_gate.passed, out.release_gate.failures
    assert out.bundle_sha256
    assert out.bundle_bytes
    # Bundle-signing contract: signer was invoked with the canonical bytes.
    assert len(art.signature_bytes) == 32  # mock produces SHA-256


def test_pipeline_refuses_to_promote_on_invariant_failure():
    """ECE gate failure (e.g. synthetic random label noise) raises
    CalibrationInvariantError before signing.
    """
    # Use a label-independent synthetic set: head cannot learn.
    rng = np.random.default_rng(9)
    items = []
    for i in range(400):
        label = int(rng.integers(0, 4))
        axes = {k: float(rng.random()) for k in AXES}
        u = {k: float(rng.random() * 0.2) for k in AXES}
        r = {k: float(rng.random()) for k in AXES}
        items.append(
            CalibrationItem(
                item_id=f"noise-{i}",
                axes=axes,
                uncertainties=u,
                reliability_priors=r,
                S_lambda=float(rng.random()),
                N_eff=float(rng.random() * 5),
                semantic_entropy_norm=float(rng.random()),
                ood_flag=False,
                jury_agreement=float(rng.random()),
                label=label,
                true_S=float(rng.random()),
                axis_load_bucket="A",
                source_type="peer_reviewed",
                attribution_correct=True,
            )
        )
    signer = _MockSigner()
    cfg = CalibrationConfig(
        code_version="test-v", nli_revision="rev-pinned-0"
    )
    with pytest.raises(CalibrationInvariantError):
        calibrate_all(items, signer, cfg)


def test_empty_items_raises():
    with pytest.raises(ValueError, match="non-empty"):
        calibrate_all([], _MockSigner(), CalibrationConfig(code_version="v"))


def test_canonical_bytes_stable():
    """Canonical bytes are deterministic given the same artifact inputs."""
    art = CalibrationArtifact(calibration_set_id="abc", code_version="v")
    b1 = _canonical_bytes(art)
    b2 = _canonical_bytes(art)
    assert b1 == b2


def test_signed_artifact_roundtrip():
    items = _synthetic_dataset(600, seed=99)
    signer = _MockSigner()
    out = calibrate_all(
        items,
        signer,
        CalibrationConfig(code_version="v", nli_revision="r"),
    )
    # Canonical bytes include only the fit content (NOT signature_bytes/
    # signed_at/signing_key_id), so recomputing them after signing must
    # match the bundle that was signed.
    assert _canonical_bytes(out.artifact) == out.bundle_bytes
    # Re-signing the same bundle with the mock produces the same digest
    # (deterministic mock); the signer was actually invoked.
    expected = hashlib.sha256(b"sig:" + out.bundle_bytes).digest()
    assert out.artifact.signature_bytes == expected
