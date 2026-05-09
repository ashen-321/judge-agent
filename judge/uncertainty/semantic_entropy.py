"""Semantic-entropy clustering (Farquhar 2024 / design Appendix C).

Measures uncertainty in MEANING space, not token space: cluster
paraphrase-equivalent samples under bidirectional NLI entailment, then
compute Shannon entropy over the cluster distribution.

Design hooks (§C.9 invariants):
  - NLI model+revision pinned at calibration time. A revision mismatch at
    inference is a HARD ABORT (``NLIVersionMismatch``) per
    deploy §CORE BEHAVIORS 2.
  - tau_ent is LEARNED on a labeled paraphrase-equivalence validation
    split (default 0.5 is the population optimum, not a freeze).
  - Single-linkage agglomerative clustering on bidirectional-entailment
    edges with a purity guard: clusters with mean p_ent < 0.7 are split
    until each component satisfies purity or has |C|=1.
  - Sample-pair NLI lookups are cached by ``(sample_i_hash, sample_j_hash)``
    so recurrent calls are cheap.
  - Fallback path on NLI unavailable: string-canonicalization self-
    consistency entropy (§C.8). Flagged ``sem_ent_method='string_fallback'``.

This module has NO torch dependency; the real DeBERTa-v3 NLI loads via
``transformers`` in a separate runtime path gated by env vars. In tests
we pass a deterministic mock :class:`NLIClient` implementation whose
``score_pair`` returns deterministic p_ent values.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol

import numpy as np
import structlog

_LOGGER = structlog.get_logger(__name__)


# Sentinel for "all-distinct, no-entailment" sanity invariant tolerance.
_LOG_K_EPS = 1e-6


# --- Public data model -----------------------------------------------------


@dataclass(frozen=True)
class Sample:
    """One generated sample used for semantic-entropy clustering.

    ``text`` is the generated output. ``seq_logprob`` is the generating
    model's sequence log-probability (None if unavailable). ``token_len``
    is the token count used for length-normalisation in the
    length-normalised weighting scheme.
    """

    text: str
    seq_logprob: float | None = None
    token_len: int | None = None

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SemEntParams:
    """Clustering + weighting knobs (all learned, not hard-coded).

    Defaults match §C.1-§C.4 but the trainer must override these from
    the loaded :class:`judge.calibration.CalibrationArtifact`.
    """

    tau_ent: float = 0.5
    """Bidirectional-entailment threshold. LEARNED at calibration time."""

    purity_min: float = 0.7
    """Cluster purity guard: split clusters with mean p_ent below this."""

    weighting: str = "uniform"  # "uniform" | "length_normalized"
    """Cluster probability scheme."""

    abstain_threshold: float = 0.5
    """H*_sem (normalized) threshold. LEARNED at calibration time."""


@dataclass
class SemEntResult:
    """Output of :func:`semantic_entropy`.

    Attributes
    ----------
    H:
        Semantic entropy in nats.
    H_norm:
        ``H / log(K)`` in [0, 1]; -1 for K < 2 (indicates degraded mode).
    clusters:
        List of clusters; each cluster is a list of sample indices into
        the input.
    cluster_probs:
        Probability mass assigned to each cluster; aligned to ``clusters``.
    method:
        ``"nli"`` or ``"string_fallback"``.
    nli_revision:
        HF revision hash of the NLI model used, or None for fallback.
    degraded:
        True when K < 2 or an operational anomaly degrades the signal.
    ambiguous_pair_fraction:
        Fraction of pairs with |p_ent - tau_ent| < 0.05 (§C.5 threshold
        boundary). Surfaced for monitor.py drift watches.
    nli_calls:
        Count of NLI inferences (uncached + cached) for cost tracking.
    """

    H: float
    H_norm: float
    clusters: list[list[int]]
    cluster_probs: list[float]
    method: str
    nli_revision: str | None
    degraded: bool = False
    ambiguous_pair_fraction: float = 0.0
    nli_calls: int = 0
    notes: dict[str, Any] = field(default_factory=dict)


# --- NLI client protocol ---------------------------------------------------


class NLIClient(Protocol):
    """Minimal NLI contract.

    Real implementations wrap `microsoft/deberta-v3-large-mnli` via
    transformers; in tests a deterministic mock returns p_ent from a
    canned pair->score table.
    """

    revision: str

    def healthy(self) -> bool: ...

    def score_pair(self, premise: str, hypothesis: str) -> float:
        """Return p_entailment for premise -> hypothesis in [0, 1]."""
        ...


# --- Exceptions ------------------------------------------------------------


class NLIVersionMismatch(RuntimeError):
    """NLI revision at inference does not match calibration pinning."""


# --- Core: bidirectional-entailment clustering ----------------------------


def _union_find_components(n: int, edges: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Union-Find connected components."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    groups: dict[int, list[int]] = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)
    return list(groups.values())


def _cluster_mean_p_ent(
    cluster: list[int],
    pair_scores: dict[tuple[int, int], float],
) -> float:
    """Mean symmetric p_ent across pairs within a cluster.

    Uses ``(p_ent(i->j) + p_ent(j->i)) / 2``. Empty-pair clusters (size 1)
    return 1.0 (purity trivially satisfied).
    """
    if len(cluster) < 2:
        return 1.0
    total = 0.0
    count = 0
    for a_idx in range(len(cluster)):
        for b_idx in range(a_idx + 1, len(cluster)):
            i, j = cluster[a_idx], cluster[b_idx]
            p_ij = pair_scores.get((i, j), 0.0)
            p_ji = pair_scores.get((j, i), 0.0)
            total += (p_ij + p_ji) / 2.0
            count += 1
    return total / count if count else 1.0


def _split_weakest_edge(
    cluster: list[int],
    pair_scores: dict[tuple[int, int], float],
    tau_ent: float,
    purity_min: float,
) -> list[list[int]]:
    """Purity guard split (§C.3).

    Recursively remove the weakest bidirectional edge until every
    component either satisfies purity_min or collapses to a singleton.
    """
    if len(cluster) < 3:
        return [cluster]
    if _cluster_mean_p_ent(cluster, pair_scores) >= purity_min:
        return [cluster]

    # Build the subgraph of bidirectional-entailment edges within the cluster
    # and pick the edge with the lowest combined score to remove.
    edges: list[tuple[int, int, float]] = []
    for a_idx in range(len(cluster)):
        for b_idx in range(a_idx + 1, len(cluster)):
            i, j = cluster[a_idx], cluster[b_idx]
            p_ij = pair_scores.get((i, j), 0.0)
            p_ji = pair_scores.get((j, i), 0.0)
            if p_ij >= tau_ent and p_ji >= tau_ent:
                edges.append((i, j, p_ij + p_ji))
    if not edges:
        # No bidirectional edges -> cluster was a union of weak linkages;
        # fall back to singletons.
        return [[x] for x in cluster]

    edges.sort(key=lambda e: e[2])
    # Remove the weakest edge and recompute components inside this cluster.
    weak_i, weak_j, _ = edges[0]
    kept_edges = [(i, j) for (i, j, _) in edges[1:]]
    # Remap to local indices for union-find.
    local = {node: idx for idx, node in enumerate(cluster)}
    local_edges = [(local[i], local[j]) for i, j in kept_edges]
    components = _union_find_components(len(cluster), local_edges)
    out: list[list[int]] = []
    for comp in components:
        sub = [cluster[x] for x in comp]
        out.extend(_split_weakest_edge(sub, pair_scores, tau_ent, purity_min))
    return out


def _bidir_entail_clusters(
    samples: list[Sample],
    nli: NLIClient,
    params: SemEntParams,
    nli_cache: dict[tuple[str, str], float] | None = None,
) -> tuple[list[list[int]], dict[tuple[int, int], float], int, float]:
    """Cluster samples by bidirectional entailment.

    Returns (clusters, pair_scores, nli_calls, ambiguous_pair_fraction).
    """
    K = len(samples)
    if nli_cache is None:
        nli_cache = {}
    pair_scores: dict[tuple[int, int], float] = {}
    nli_calls = 0
    ambiguous = 0
    pair_count = 0

    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            key = (samples[i].content_hash, samples[j].content_hash)
            if key in nli_cache:
                p = nli_cache[key]
            else:
                p = float(nli.score_pair(samples[i].text, samples[j].text))
                nli_cache[key] = p
                nli_calls += 1
            pair_scores[(i, j)] = p

    # Bidirectional entailment edges: i<->j iff both directions >= tau.
    bidir_edges: list[tuple[int, int]] = []
    for i in range(K):
        for j in range(i + 1, K):
            p_ij = pair_scores.get((i, j), 0.0)
            p_ji = pair_scores.get((j, i), 0.0)
            # Ambiguous pair tracking (§C.5)
            if (
                abs(p_ij - params.tau_ent) < 0.05
                and abs(p_ji - params.tau_ent) < 0.05
            ):
                ambiguous += 1
            pair_count += 1
            if p_ij >= params.tau_ent and p_ji >= params.tau_ent:
                bidir_edges.append((i, j))

    components = _union_find_components(K, bidir_edges)
    # Apply the purity guard.
    guarded: list[list[int]] = []
    for comp in components:
        guarded.extend(
            _split_weakest_edge(comp, pair_scores, params.tau_ent, params.purity_min)
        )
    ambiguous_frac = ambiguous / pair_count if pair_count else 0.0
    return guarded, pair_scores, nli_calls, ambiguous_frac


def _cluster_probs(
    clusters: list[list[int]],
    samples: list[Sample],
    weighting: str,
) -> list[float]:
    """Assign probability mass to clusters (§C.4).

    - ``uniform``: P(c) = |c| / K
    - ``length_normalized``: P(c) ∝ sum_{y∈c} exp((1/|y|) log p(y))
    """
    K = len(samples)
    if weighting == "uniform":
        return [len(c) / K for c in clusters]

    if weighting == "length_normalized":
        # If any sample in any cluster lacks seq_logprob, silently fall
        # back to uniform (documented in Appendix C.4).
        missing = any(
            s.seq_logprob is None or s.token_len is None or s.token_len <= 0
            for s in samples
        )
        if missing:
            _LOGGER.warning(
                "sem_ent.length_normalized.missing_logprobs.fallback_uniform",
                n_samples=K,
            )
            return [len(c) / K for c in clusters]

        weights: list[float] = []
        for c in clusters:
            w = 0.0
            for idx in c:
                s = samples[idx]
                assert s.seq_logprob is not None and s.token_len is not None
                w += math.exp(s.seq_logprob / s.token_len)
            weights.append(w)
        total = sum(weights)
        if total <= 0:
            return [len(c) / K for c in clusters]
        return [w / total for w in weights]

    raise ValueError(f"Unknown weighting scheme: {weighting!r}")


def _shannon(probs: Iterable[float]) -> float:
    """Shannon entropy in nats; skip zero probabilities."""
    return -sum(p * math.log(p) for p in probs if p > 0)


# --- Public entry point ----------------------------------------------------


def semantic_entropy(
    samples: list[Sample],
    nli: NLIClient | None,
    params: SemEntParams,
    *,
    nli_cache: dict[tuple[str, str], float] | None = None,
    calibration_nli_revision: str | None = None,
) -> SemEntResult:
    """Compute semantic entropy over a sample list.

    Parameters
    ----------
    samples:
        Generated samples. If K=0 returns degraded mode.
    nli:
        Pinned NLI client (bidirectional-entailment scorer). If None or
        ``nli.healthy() is False``, fall back to §C.8 string
        canonicalisation entropy.
    params:
        Learned clustering knobs from the calibration artifact.
    nli_cache:
        Optional caller-owned cache keyed by
        ``(sample_i_hash, sample_j_hash)``.
    calibration_nli_revision:
        When set, the nli.revision must match exactly; otherwise we
        raise :class:`NLIVersionMismatch` (deploy §CORE BEHAVIORS 2).

    Returns
    -------
    SemEntResult
        Entropy, clusters, cluster-level probabilities, and metadata.
    """
    K = len(samples)

    # §C.5 K=1 degraded mode.
    if K == 0:
        return SemEntResult(
            H=0.0,
            H_norm=-1.0,
            clusters=[],
            cluster_probs=[],
            method="degraded",
            nli_revision=None,
            degraded=True,
            notes={"reason": "no_samples"},
        )
    if K == 1:
        return SemEntResult(
            H=0.0,
            H_norm=-1.0,
            clusters=[[0]],
            cluster_probs=[1.0],
            method="degraded",
            nli_revision=None,
            degraded=True,
            notes={"reason": "K=1"},
        )

    # NLI availability check + version pinning (§C.9.4).
    if nli is not None and nli.healthy():
        if (
            calibration_nli_revision is not None
            and nli.revision != calibration_nli_revision
        ):
            raise NLIVersionMismatch(
                f"sem_ent_nli_version_mismatch: calibration pinned "
                f"{calibration_nli_revision!r}, runtime has {nli.revision!r}."
            )
        return _nli_path(samples, nli, params, nli_cache)

    # §C.8 fallback.
    return _string_fallback_entropy(samples, params)


def _nli_path(
    samples: list[Sample],
    nli: NLIClient,
    params: SemEntParams,
    nli_cache: dict[tuple[str, str], float] | None,
) -> SemEntResult:
    clusters, _pair_scores, nli_calls, ambiguous_frac = _bidir_entail_clusters(
        samples, nli, params, nli_cache
    )
    probs = _cluster_probs(clusters, samples, params.weighting)
    H = _shannon(probs)
    H_norm = H / math.log(len(samples)) if len(samples) > 1 else 0.0
    # §C.9.1 bounds check (defensive).
    if H_norm < -_LOG_K_EPS or H_norm > 1.0 + _LOG_K_EPS:
        _LOGGER.warning(
            "sem_ent.norm.out_of_bounds", H_norm=H_norm, K=len(samples)
        )
    H_norm = float(max(0.0, min(1.0, H_norm)))
    return SemEntResult(
        H=H,
        H_norm=H_norm,
        clusters=clusters,
        cluster_probs=probs,
        method="nli",
        nli_revision=nli.revision,
        degraded=False,
        ambiguous_pair_fraction=ambiguous_frac,
        nli_calls=nli_calls,
    )


# --- Fallback (§C.8) ------------------------------------------------------

_WS_RE = re.compile(r"\s+")


def _canonicalize(text: str) -> str:
    """Normalize-string self-consistency canonicalization.

    Lowercase, collapse whitespace, strip punctuation at boundaries.
    For code/math, a higher-fidelity canonicalisation (``black`` for
    Python, ``gofmt`` for Go, SymPy ``simplify`` for math) would be
    plugged in here; in the NLI-unavailable fallback we only assume
    plain prose.
    """
    t = text.strip().lower()
    t = _WS_RE.sub(" ", t)
    # Strip trailing punctuation that often differs across samples.
    t = t.rstrip(".,;:!?")
    return t


def _string_fallback_entropy(
    samples: list[Sample],
    params: SemEntParams,
) -> SemEntResult:
    """Normalized-string self-consistency entropy (§C.8)."""
    by_hash: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        canon = _canonicalize(s.text)
        h = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        by_hash.setdefault(h, []).append(i)
    clusters = list(by_hash.values())
    probs = _cluster_probs(clusters, samples, weighting="uniform")
    H = _shannon(probs)
    H_norm = H / math.log(len(samples)) if len(samples) > 1 else 0.0
    H_norm = float(max(0.0, min(1.0, H_norm)))
    return SemEntResult(
        H=H,
        H_norm=H_norm,
        clusters=clusters,
        cluster_probs=probs,
        method="string_fallback",
        nli_revision=None,
        degraded=False,
        ambiguous_pair_fraction=0.0,
        nli_calls=0,
        notes={
            "fallback_reason": "nli_unavailable",
            "caveat": "String fallback is a lower bound on true semantic "
                      "entropy; paraphrases with different strings become "
                      "distinct clusters. High is a valid 'diverse outputs' "
                      "signal; low must NOT be interpreted as agreement.",
        },
    )
