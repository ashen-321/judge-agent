"""Per-tier disclosure redactor (deploy §TRUST Disclosure policy).

Reads `config/disclosure.yaml` and (optionally) `config/disclosure.<tenant>.yaml`.
The base spec lists the VISIBLE paths per tier; the redactor zero-fills
paths that are NOT visible (either explicitly hidden or implicitly so
because no visible prefix matches).

Tenant override merge rules:
- A tenant file MAY add fields to `hidden` for the submitter/operator
  tiers (tighter disclosure).
- A tenant file MAY NOT widen the auditor tier (which is "*").
- A tenant file MAY NOT hide fields the base submitter tier marks
  visible — tightening submitter visibility is handled upstream via
  policy, not through the redactor.

Design note — "redact then reconstruct via model_construct".
The Verdict schema has required sub-models (jury, rationale, provenance)
with typed constraint fields (Literal, ge/le, enums). Zero-filling them
would break validation. So the redactor:
  1. Zeros leaves at hidden paths in the model-dumped dict.
  2. Zeros every leaf under top-level keys not visible.
  3. Calls `Verdict.model_construct(**dict)` to bypass re-validation.

The returned Verdict is NOT a validated model — it is a *rendered*
view. The `redactions_applied` list is the authoritative record of
what was masked; consumers MUST treat every listed path as ABSENT,
not merely zero-valued.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from schemas.provenance import DisclosureTier
from schemas.verdict import Verdict


@dataclass
class _TierSpec:
    """Per-tier visible/hidden set."""

    tier: str
    visible_paths: list[str]
    hidden_paths: list[str]

    @property
    def is_wildcard(self) -> bool:
        return "*" in self.visible_paths


class DisclosureRedactor:
    """Apply per-tier masking to a Verdict."""

    def __init__(
        self,
        base_yaml_path: str | Path,
        tenant_override_path: str | Path | None = None,
    ) -> None:
        self.base_path = Path(base_yaml_path)
        self.tenant_override_path = (
            Path(tenant_override_path) if tenant_override_path else None
        )
        self._specs: dict[str, _TierSpec] = {}
        self._load()

    def _load(self) -> None:
        base = yaml.safe_load(self.base_path.read_text())
        tiers_cfg = base.get("tiers", {})
        for tier_name, cfg in tiers_cfg.items():
            self._specs[tier_name] = _TierSpec(
                tier=tier_name,
                visible_paths=list(cfg.get("visible", [])),
                hidden_paths=list(cfg.get("hidden", [])),
            )
        if self.tenant_override_path and self.tenant_override_path.exists():
            self._apply_tenant_override()

    def _apply_tenant_override(self) -> None:
        assert self.tenant_override_path is not None
        data = yaml.safe_load(self.tenant_override_path.read_text()) or {}
        tiers_cfg = data.get("tiers", {})
        base_submitter_visible = {
            p
            for p in self._specs.get(
                "submitter", _TierSpec("submitter", [], [])
            ).visible_paths
            if p != "*"
        }
        for tier_name, cfg in tiers_cfg.items():
            if tier_name not in self._specs:
                self._specs[tier_name] = _TierSpec(
                    tier=tier_name, visible_paths=[], hidden_paths=[]
                )
            spec = self._specs[tier_name]
            if tier_name == "auditor":
                # Tenant cannot widen the auditor tier away from "*".
                if spec.is_wildcard:
                    continue
            extra_hidden = list(cfg.get("hidden", []))
            for path in extra_hidden:
                if tier_name == "submitter" and path in base_submitter_visible:
                    continue
                if path not in spec.hidden_paths:
                    spec.hidden_paths.append(path)

    # ------------------------------------------------------------------ #
    # Apply
    # ------------------------------------------------------------------ #

    def apply(
        self, verdict: Verdict, tier: DisclosureTier
    ) -> tuple[Verdict, list[str]]:
        """Mask fields per tier; return (redacted_verdict, redactions_applied).

        See module docstring for the zero-fill semantics.
        """
        spec = self._specs.get(tier.value)
        if spec is None:
            raise ValueError(f"unknown disclosure tier: {tier.value}")
        as_dict: dict[str, Any] = verdict.model_dump(mode="python")
        redactions: list[str] = []

        if spec.is_wildcard:
            as_dict["disclosure_level"] = tier.value
            as_dict["redactions_applied"] = []
            # Auditor tier: full payload, validated normally.
            return Verdict.model_validate(as_dict), []

        visible_prefixes = set(spec.visible_paths)
        hidden_paths = set(spec.hidden_paths)
        always_keep = {"disclosure_level", "redactions_applied", "verdict_id"}

        # (1) Zero explicit hidden paths.
        for path in sorted(hidden_paths):
            if _zero_leaf_at(as_dict, path):
                redactions.append(path)

        # (2) For each top-level key not covered by visible prefixes,
        #     zero its contents while preserving the dict shape.
        top_level_visible = {p.split(".", 1)[0] for p in visible_prefixes} | always_keep
        for k in list(as_dict.keys()):
            if k in top_level_visible:
                continue
            if _zero_top_level(as_dict, k):
                redactions.append(k)

        as_dict["disclosure_level"] = tier.value
        as_dict["redactions_applied"] = sorted(set(redactions))
        # Bypass re-validation: the redacted view deliberately violates
        # Literal / typed-field constraints on masked leaves. Consumers
        # must read `redactions_applied` to know what was hidden.
        redacted = _construct_verdict(as_dict)
        return redacted, sorted(set(redactions))


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #


def _construct_verdict(as_dict: dict[str, Any]) -> Verdict:
    """Build a Verdict model WITHOUT Pydantic validation, recursing
    through sub-models so attribute access works on the redacted view.

    Uses Pydantic v2's `model_construct()` to skip validation on the
    masked leaves (Literals set to "", numerics zeroed, Optional → None).
    """
    from pydantic import BaseModel

    def _coerce(model_cls: type[BaseModel], data: dict[str, Any]) -> BaseModel:
        fields = getattr(model_cls, "model_fields", {})
        kwargs: dict[str, Any] = {}
        for name, info in fields.items():
            if name not in data:
                continue
            raw = data[name]
            ann = info.annotation
            kwargs[name] = _coerce_value(ann, raw)
        # Carry extras through too (model_config allow).
        for k, v in data.items():
            if k not in fields:
                kwargs[k] = v
        return model_cls.model_construct(**kwargs)

    def _coerce_value(ann: Any, raw: Any) -> Any:
        if raw is None:
            return None
        if isinstance(raw, dict) and isinstance(ann, type) and issubclass(ann, BaseModel):
            return _coerce(ann, raw)
        # Handle list[SomeModel]
        origin = getattr(ann, "__origin__", None)
        args = getattr(ann, "__args__", ())
        if origin is list and args:
            inner = args[0]
            if isinstance(inner, type) and issubclass(inner, BaseModel):
                return [_coerce(inner, item) if isinstance(item, dict) else item for item in raw]
        # Union / Optional: try the non-None member if raw is not None.
        if origin is not None and origin.__class__.__name__ == "UnionType":
            # Handled below by fallthrough
            pass
        import types
        import typing
        if origin is typing.Union or isinstance(ann, types.UnionType):
            for candidate in args:
                if candidate is type(None):
                    continue
                if isinstance(raw, dict) and isinstance(candidate, type) and issubclass(candidate, BaseModel):
                    return _coerce(candidate, raw)
            return raw
        return raw

    return _coerce(Verdict, as_dict)  # type: ignore[return-value]


# Leaf fields that are Optional in the schema and can be set to None
# without breaking validation. For required scalar leaves, we zero to
# the type-appropriate empty value.
# Dotted paths whose value is a required nested Pydantic sub-model with
# Literal/constraint fields. When these are in `hidden`, we zero them
# leaf-by-leaf (preserving the dict structure + Literal values) rather
# than wholesale replacing with {}.
_SUBMODEL_LEAVES: frozenset[str] = frozenset(
    {
        "jury.construction_rationale",
    }
)


_OPTIONAL_LEAVES: frozenset[str] = frozenset(
    {
        "provenance.signature",
        "provenance.retrieval",
        "provenance.provider_response_cache_ref",
        "provenance.pre_redaction_artifact_hash",
        "provenance.prev_hash",
        "faithfulness_audit",
    }
)


def _zero_for_leaf(value: Any) -> Any:
    """Return a zero-equivalent of the same container/type as `value`."""
    if isinstance(value, list):
        return []
    if isinstance(value, dict):
        return {}
    if isinstance(value, str):
        return ""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        # Preserving the numeric type keeps Pydantic happy on required
        # numeric fields that are part of a sub-model we need to keep.
        return type(value)(0)
    return None


def _zero_leaf_at(doc: dict[str, Any], dotted: str) -> bool:
    """Zero the leaf at `dotted`. For Optional leaves set to None.

    If the leaf itself is a dict (e.g., `jury.construction_rationale`,
    which is a required sub-model), we recursively zero its leaves
    rather than flattening so the Pydantic schema still validates.
    """
    parts = dotted.split(".")
    cur: Any = doc
    for p in parts[:-1]:
        if not isinstance(cur, dict) or p not in cur:
            return False
        cur = cur[p]
    if not isinstance(cur, dict):
        return False
    last = parts[-1]
    if last not in cur:
        return False
    if dotted in _OPTIONAL_LEAVES:
        cur[last] = None
        return True
    leaf = cur[last]
    if isinstance(leaf, dict) and dotted in _SUBMODEL_LEAVES:
        # Required Pydantic sub-model at this path: zero its contents
        # leaf-by-leaf so the schema still validates.
        cur[last] = _zero_structure_preserving(leaf)
    else:
        # Data dict / scalar / list — replace wholesale with the
        # type-appropriate zero.
        cur[last] = _zero_for_leaf(leaf)
    return True


def _zero_top_level(doc: dict[str, Any], key: str) -> bool:
    """Zero every leaf under top-level `key` while preserving container shape.

    For required top-level sub-models (Jury, Rationale, Provenance) we
    zero-fill recursively so Pydantic validation still passes. For
    Optional top-level fields (faithfulness_audit), we set to None.
    """
    if key not in doc:
        return False
    if key in _OPTIONAL_LEAVES or f"{key}" in {"faithfulness_audit"}:
        doc[key] = None
        return True
    doc[key] = _zero_structure_preserving(doc[key])
    return True


_PRESERVE_LITERAL_KEYS: frozenset[str] = frozenset(
    {
        # Literal-typed fields in the Verdict schema that reject "" / 0 / None.
        # Preserved so Pydantic still validates; `redactions_applied` remains
        # the authoritative "this sub-tree was masked" signal.
        "budget_tier",
        "intensity",
        "artifact_type",
        "axis",
        "alg",
        "dominant_component",
        "label",
        "status",
        "type",
    }
)


def _zero_structure_preserving(value: Any, _key: str | None = None) -> Any:
    """Recursively zero leaves, keeping dict keys + list length rules.

    Keys in `_PRESERVE_LITERAL_KEYS` retain their original value so
    Pydantic Literal-typed fields validate cleanly.
    """
    if isinstance(value, dict):
        return {
            k: (v if k in _PRESERVE_LITERAL_KEYS else _zero_structure_preserving(v, k))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return []
    if _key in _PRESERVE_LITERAL_KEYS:
        return value
    return _zero_for_leaf(value)
