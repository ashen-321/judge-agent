"""On-disk calibration bundle loader (v0).

A full `CalibrationArtifact` (`judge/calibration/__init__.py:95`) carries
numpy-backed ordinal-head state, conformal quantile tables, and a KMS
signature. The v0 loader handles only the JSON-serializable subset needed
by `judge.wiring_anthropic`:

    <root>/<bundle_id>/artifact.json

with required keys `calibration_set_id`, `thresholds`, `reliability_priors`.

`scripts/calibrate.py` writes this layout: the trainer's canonical bundle
payload plus `signature_bytes` (hex), `signing_key_id` and `signed_at`.
:func:`signed_bundle_bytes` rebuilds the exact bytes that were signed, which
`scripts/rollout_calibration.py` verifies.

KMS verification at load time and numpy tensor loading are follow-ups.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("judge.calibration.loader")

_REQUIRED_TOP_KEYS = ("calibration_set_id", "thresholds", "reliability_priors")
_REQUIRED_THRESHOLD_KEYS = ("tau_reject", "tau_accept")
# Fields added to artifact.json after signing; not part of the signed bytes.
SIGNATURE_KEYS = ("signature_bytes", "signing_key_id", "signed_at")


class CalibrationBundleError(ValueError):
    """Bundle present on disk but malformed / missing required fields."""


@dataclass(frozen=True)
class LoadedBundle:
    calibration_set_id: str
    thresholds: dict[str, float]
    reliability_priors: dict[str, float]
    code_version: str | None = None
    ordinal_head_state: dict[str, Any] | None = None
    conformal_q_hat: dict[str, Any] | None = None
    signed: bool = False
    source_path: Path | None = None
    extras: dict[str, Any] = field(default_factory=dict)


def load_bundle(
    bundle_id: str | None,
    root: Path | str = "./calibration",
) -> LoadedBundle | None:
    """Return the parsed bundle, or None if unavailable.

    Returns None when:
      * `bundle_id` is falsy (nothing configured), or
      * the bundle directory / artifact.json does not exist.

    Raises `CalibrationBundleError` when the file exists but is invalid —
    callers should treat that as a hard deployment error, not a
    graceful-degradation path.
    """
    if not bundle_id:
        return None
    root = Path(root)
    path = root / bundle_id / "artifact.json"
    if not path.exists():
        log.warning("calibration_loader.missing bundle_id=%s path=%s", bundle_id, path)
        return None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CalibrationBundleError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise CalibrationBundleError(f"{path}: top-level must be a JSON object")

    missing = [k for k in _REQUIRED_TOP_KEYS if k not in raw]
    if missing:
        raise CalibrationBundleError(f"{path}: missing required keys: {missing}")

    thresholds = raw["thresholds"]
    if not isinstance(thresholds, dict):
        raise CalibrationBundleError(f"{path}: 'thresholds' must be an object")
    missing_thr = [k for k in _REQUIRED_THRESHOLD_KEYS if k not in thresholds]
    if missing_thr:
        raise CalibrationBundleError(
            f"{path}: thresholds missing required keys: {missing_thr}"
        )

    priors = raw["reliability_priors"]
    if not isinstance(priors, dict):
        raise CalibrationBundleError(f"{path}: 'reliability_priors' must be an object")

    set_id = raw["calibration_set_id"]
    if set_id != bundle_id:
        # Non-fatal but worth flagging loudly.
        log.warning(
            "calibration_loader.id_mismatch requested=%s found=%s",
            bundle_id,
            set_id,
        )

    known = set(_REQUIRED_TOP_KEYS) | {
        "code_version",
        "ordinal_head_state",
        "conformal_q_hat",
        "signature_bytes",
    }
    extras = {k: v for k, v in raw.items() if k not in known}

    return LoadedBundle(
        calibration_set_id=str(set_id),
        thresholds={str(k): float(v) for k, v in thresholds.items()},
        reliability_priors={str(k): float(v) for k, v in priors.items()},
        code_version=raw.get("code_version"),
        ordinal_head_state=raw.get("ordinal_head_state"),
        conformal_q_hat=raw.get("conformal_q_hat"),
        signed=bool(raw.get("signature_bytes")),
        source_path=path,
        extras=extras,
    )


def signed_bundle_bytes(raw: dict[str, Any]) -> bytes:
    """Canonical bytes covered by the artifact signature.

    Mirrors `judge.calibration.trainer._canonical_bytes`: the artifact.json
    object minus the signature fields, serialized with sorted keys.
    """
    payload = {k: v for k, v in raw.items() if k not in SIGNATURE_KEYS}
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def describe_bundle(bundle: LoadedBundle | None) -> dict[str, Any]:
    if bundle is None:
        return {"calibration_id": None, "signed": False, "thresholds": None}
    return {
        "calibration_id": bundle.calibration_set_id,
        "signed": bundle.signed,
        "thresholds": dict(bundle.thresholds),
        "code_version": bundle.code_version,
        "source_path": str(bundle.source_path) if bundle.source_path else None,
    }
