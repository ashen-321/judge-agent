# Glossary of Uncertainty Terms

Stable anchors for the rationale narrator (`judge/explainer.py`).
Referenced from `confidence.dominant_component` in every verdict.

---

## <a id="aleatoric"></a>Aleatoric uncertainty

Irreducible variability in the quantity being judged — "the world is
noisy." Two annotators can disagree not because they are wrong, but
because the claim is genuinely ambiguous.

In this system: approximated as `(1/K) Σ H[p_k]` across an ensemble of K
jurors, from the BALD identity (Houlsby 2011). Under heterogeneous LLM
ensembles this conflates true label noise with model-disagreement
artefacts — triangulate with semantic entropy.

## <a id="epistemic"></a>Epistemic uncertainty

Reducible uncertainty that more evidence or better models could lower —
"the judge is uncertain." Complement of aleatoric in the BALD
decomposition.

Computed as `H[bar p] - (1/K) Σ H[p_k]`.

High epistemic → acquire more evidence (wider retrieval, more jurors,
longer debate) rather than abstain.

## <a id="semantic-entropy"></a>Semantic entropy

Entropy computed over **meaning equivalence classes**, not token
strings (Farquhar et al., *Nature* 2024). Samples are clustered by
bidirectional NLI entailment; entropy is taken over cluster
probabilities.

Implementation: `judge/uncertainty/semantic_entropy.py`. NLI model and
revision are pinned in the calibration artifact; a mismatch is a hard
abort.

**Why it matters:** two paraphrased outputs look different at the token
level but represent the same meaning. Semantic entropy ignores paraphrase
diversity, which is a measurable improvement for hallucination detection.

## <a id="perturbation-stability"></a>Perturbation stability

Invariance of the verdict to small-input perturbations: paraphrase,
reorder, field-rename. High perturbation stability → the verdict does
not hinge on incidental formatting; low stability → the model is
latching on to surface features.

Computed as the fraction of perturbations that yield the same verdict
label.

## <a id="n-eff"></a>N_eff (effective sample size)

The effective number of **independent** evidence channels, given the
observed correlation between them:
$$N_{\text{eff}} = \frac{k}{\tfrac{1}{k}\sum_{i,j}\Sigma_{ij}}$$
With uncorrelated channels Σ=I, N_eff ≈ k; with fully correlated
channels, N_eff → 1.

Used in the aggregator to prevent over-counting redundant evidence
(`judge/aggregator/ess_scaling.py`). Falls below 2 → low_effective_channels abstention.

## <a id="ood"></a>Out-of-distribution (OOD)

The input artifact is unlike anything in the calibration set, so the
calibration guarantees do not transfer. Detected via Mahalanobis or
energy-score on input embeddings against the calibration distribution.

On OOD: widen CP interval, tighten α, recommend human review.

## <a id="dawid-skene"></a>Dawid–Skene (DS) aggregator

A hierarchical latent-truth model with per-channel confusion matrices
and a shared discrete latent regime (`judge/aggregator/dawid_skene.py`).
Activated when the calibration set is large enough (gate in
`judge/calibration/ds_fit.py`: ≥5,000 items and DS beats ESS-scaling by
>2 nats/item on held-out CV).

Until then, the simpler ESS-scaling aggregator is used.

## <a id="conformal-regression"></a>Split conformal regression

Distribution-free interval on the continuous aggregate S with coverage
≥ 1−α under exchangeability. Nonconformity score is |Ŝ − y|; interval
is `[Ŝ − q̂, Ŝ + q̂]` for q̂ the empirical (1−α)-quantile.

## <a id="aps-raps"></a>APS / RAPS prediction set

Distribution-free prediction set on the discrete verdict label. RAPS
adds a regularizer that penalizes large sets on tail classes like
`Likely_Flawed` (Romano–Sesia–Candès 2020).

## <a id="aci"></a>Adaptive Conformal Inference (ACI)

Online α-update procedure that tracks nominal coverage under drift
(Gibbs & Candès 2021): `α_t ← α_{t-1} + γ · (𝟙[y_t ∉ C_{t-1}] − α)`.
Shadow-ACI ALWAYS runs in parallel with Split-CP; if 7-day coverage
drifts >2pp, production switches to the ACI quantile and recalibration
is triggered.

## <a id="hard-gate"></a>Hard gate

A LEARNED threshold on a critical axis (Logical, Math, Risk) that, when
tripped, caps the verdict at `Likely_Flawed` regardless of the weighted
sum. Learned on the calibration set by cost-weighted selective risk;
never a magic number.

## <a id="s-lambda"></a>S_λ (uncertainty-penalized aggregate)

Secondary invariant used as a release gate. Computed as
`S_λ = Σ w_i s_i (1 − λ u_i)`; if
`|top_p_ord − σ(S_λ)| > 0.15` on the canary set, release is blocked.
Default λ = 0.3; risk-aversion knob.
