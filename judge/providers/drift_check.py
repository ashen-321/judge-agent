"""Provider model-revision drift probe (v5 §TRUST).

Runs a canonical prompt against each registered provider/model every
`DRIFT_PROBE_INTERVAL_SECONDS` (max 15 min). Compares the response against a
stored baseline via Levenshtein + embedding distance.

On drift detection:
  - emit an alert (Prometheus gauge + structlog)
  - if DRIFT_AUTO_QUARANTINE=true, call Router.quarantine(provider_id)

Embedding distance uses a stored lookup from baseline_id → numpy vector if
available; falls back to character-n-gram cosine when SciPy / numpy-based
embeddings aren't present, so tests can run offline.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

from judge.providers.base import LLMProvider, Message, ProviderError
from judge.providers.cost_ledger import get_ledger

logger = structlog.get_logger(__name__)


DEFAULT_PROBE_INTERVAL = 15 * 60  # seconds (spec max)


# ---------------------------------------------------------------------------
# Distance functions
# ---------------------------------------------------------------------------

def levenshtein_distance(a: str, b: str) -> int:
    """Plain DP Levenshtein; tight enough at ≤ ~2000 chars per canonical probe."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            ins = curr[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            curr[j] = min(ins, dele, sub)
        prev = curr
    return prev[-1]


def normalized_levenshtein(a: str, b: str) -> float:
    """Return [0, 1]; 0 identical, 1 completely different."""
    if not a and not b:
        return 0.0
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 0.0
    return levenshtein_distance(a, b) / max_len


def _char_ngrams(s: str, n: int = 3) -> dict[str, int]:
    out: dict[str, int] = {}
    s = f"  {s}  "
    for i in range(len(s) - n + 1):
        g = s[i : i + n]
        out[g] = out.get(g, 0) + 1
    return out


def ngram_cosine_distance(a: str, b: str, *, n: int = 3) -> float:
    """1 - cosine similarity over char n-gram bag. Cheap embedding fallback."""
    ga = _char_ngrams(a, n)
    gb = _char_ngrams(b, n)
    if not ga or not gb:
        return 1.0
    dot = sum(ga[k] * gb[k] for k in ga.keys() & gb.keys())
    na = math.sqrt(sum(v * v for v in ga.values()))
    nb = math.sqrt(sum(v * v for v in gb.values()))
    if na == 0 or nb == 0:
        return 1.0
    return max(0.0, 1.0 - dot / (na * nb))


# ---------------------------------------------------------------------------
# Baseline store
# ---------------------------------------------------------------------------

@dataclass
class DriftBaseline:
    provider_id: str
    model_id: str
    prompt_id: str
    prompt: str
    baseline_response: str
    recorded_at: float


class DriftBaselineStore:
    """JSONL store for probe baselines. One row per (provider, model, prompt)."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        self._path = self._root / "drift_baselines.jsonl"
        self._index: dict[tuple[str, str, str], DriftBaseline] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        with self._path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (row["provider_id"], row["model_id"], row["prompt_id"])
                self._index[key] = DriftBaseline(**row)

    def get(self, provider_id: str, model_id: str, prompt_id: str) -> DriftBaseline | None:
        return self._index.get((provider_id, model_id, prompt_id))

    def put(self, baseline: DriftBaseline) -> None:
        key = (baseline.provider_id, baseline.model_id, baseline.prompt_id)
        self._index[key] = baseline
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(baseline.__dict__, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

class _NoOpGauge:
    def labels(self, *_a, **_kw):
        return self

    def set(self, _v):
        return None


def _get_gauge(name: str, doc: str, labels: tuple[str, ...]):
    try:
        from prometheus_client import Gauge

        try:
            return Gauge(name, doc, labels)
        except ValueError:
            from prometheus_client import REGISTRY

            existing = REGISTRY._names_to_collectors.get(name)  # type: ignore[attr-defined]
            if existing is not None:
                return existing
            return _NoOpGauge()
    except ImportError:
        return _NoOpGauge()


_drift_distance_gauge = _get_gauge(
    "judge_provider_drift_distance",
    "Provider model-revision drift distance (blended Levenshtein + embedding).",
    ("provider_id", "model_id"),
)
_drift_alert_gauge = _get_gauge(
    "judge_provider_drift_alert",
    "1 when a provider is alerting on drift.",
    ("provider_id", "model_id"),
)


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

@dataclass
class DriftThresholds:
    levenshtein: float = 0.25
    embedding: float = 0.35


@dataclass
class DriftResult:
    provider_id: str
    model_id: str
    prompt_id: str
    distance_levenshtein: float
    distance_embedding: float
    blended: float
    drifted: bool
    quarantined: bool = False


@dataclass
class DriftChecker:
    baselines: DriftBaselineStore
    thresholds: DriftThresholds = field(default_factory=DriftThresholds)
    probe_interval_s: float = DEFAULT_PROBE_INTERVAL
    auto_quarantine: bool = False
    last_probed_at: dict[tuple[str, str, str], float] = field(default_factory=dict)

    @classmethod
    def from_env(cls, baselines: DriftBaselineStore) -> DriftChecker:
        interval = int(
            os.environ.get("DRIFT_PROBE_INTERVAL_SECONDS", DEFAULT_PROBE_INTERVAL)
        )
        auto = os.environ.get("DRIFT_AUTO_QUARANTINE", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        return cls(
            baselines=baselines,
            probe_interval_s=min(interval, DEFAULT_PROBE_INTERVAL),
            auto_quarantine=auto,
        )

    def due(self, provider_id: str, model_id: str, prompt_id: str, now: float | None = None) -> bool:
        now = now or time.time()
        last = self.last_probed_at.get((provider_id, model_id, prompt_id), 0.0)
        return (now - last) >= self.probe_interval_s

    def check(
        self,
        *,
        provider: LLMProvider,
        prompt_id: str,
        prompt: str,
        router=None,  # noqa: ANN001
        tenant_id: str = "drift_probe",
        force: bool = False,
    ) -> DriftResult | None:
        """Run the drift probe. Returns None if not due (and not forced)."""
        key = (provider.provider_id, provider.model_id, prompt_id)
        now = time.time()
        if not force and not self.due(*key, now=now):
            return None
        baseline = self.baselines.get(*key)
        try:
            completion = provider.complete(
                [Message(role="user", content=prompt)],
                temperature=0.0,
                top_p=1.0,
                max_tokens=256,
                metadata={
                    "tenant_id": tenant_id,
                    "verdict_id": f"drift_probe_{now:.0f}",
                    "profile": "quick_screen",
                },
            )
        except ProviderError as e:
            logger.warning(
                "drift_check.probe_failed",
                provider_id=provider.provider_id,
                model_id=provider.model_id,
                error=str(e),
            )
            return None

        self.last_probed_at[key] = now

        if baseline is None:
            # First probe — record baseline; no drift yet.
            self.baselines.put(
                DriftBaseline(
                    provider_id=provider.provider_id,
                    model_id=provider.model_id,
                    prompt_id=prompt_id,
                    prompt=prompt,
                    baseline_response=completion.text,
                    recorded_at=now,
                )
            )
            logger.info(
                "drift_check.baseline_recorded",
                provider_id=provider.provider_id,
                model_id=provider.model_id,
            )
            return DriftResult(
                provider_id=provider.provider_id,
                model_id=provider.model_id,
                prompt_id=prompt_id,
                distance_levenshtein=0.0,
                distance_embedding=0.0,
                blended=0.0,
                drifted=False,
            )

        lev = normalized_levenshtein(baseline.baseline_response, completion.text)
        emb = ngram_cosine_distance(baseline.baseline_response, completion.text)
        blended = 0.5 * lev + 0.5 * emb
        drifted = (
            lev > self.thresholds.levenshtein or emb > self.thresholds.embedding
        )

        _drift_distance_gauge.labels(
            provider_id=provider.provider_id, model_id=provider.model_id
        ).set(blended)
        _drift_alert_gauge.labels(
            provider_id=provider.provider_id, model_id=provider.model_id
        ).set(1.0 if drifted else 0.0)

        quarantined = False
        if drifted:
            logger.warning(
                "drift_check.drift_detected",
                provider_id=provider.provider_id,
                model_id=provider.model_id,
                levenshtein=lev,
                embedding=emb,
            )
            if self.auto_quarantine and router is not None:
                router.quarantine(provider.provider_id, reason="drift")
                quarantined = True
        return DriftResult(
            provider_id=provider.provider_id,
            model_id=provider.model_id,
            prompt_id=prompt_id,
            distance_levenshtein=lev,
            distance_embedding=emb,
            blended=blended,
            drifted=drifted,
            quarantined=quarantined,
        )
