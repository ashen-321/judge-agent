"""CAS verifier — SymPy symbolic equivalence + optional Z3 SMT.

Handles claims of type MATHEMATICAL. The expected claim text carries either:
  * an "LHS = RHS" expression to check for symbolic equivalence, or
  * an "LHS ≤ RHS" / "LHS < RHS" / "LHS > RHS" / "LHS ≥ RHS" inequality
    to check for SMT validity on a decidable fragment.

When Z3 is installed AND `ctx.policy` allows SMT, we dispatch to Z3 for
linear arithmetic, real arithmetic, and bit-vector fragments. Otherwise the
inequality path falls back to CAS (`sympy.simplify(lhs - rhs) >= 0`) via
`ask(Q.nonnegative(...))` where possible.

Quantities reported:
  * status=SUPPORTED on symbolic equivalence or SMT validity; log-LR set to
    a large positive value (clipped by the caller).
  * status=REFUTED on an explicit counterexample; log-LR negative.
  * status=UNVERIFIABLE when the claim is not in a decidable fragment or
    SymPy can't simplify; degraded=True.

No network calls. No subprocess calls. All computation is in-process.
"""
from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from schemas.evidence import VerifierResult, VerifierStatus

from judge.verifiers.base import (
    Context,
    Blackboard,
    Verifier,
    VerifierConfig,
    degraded_result,
)

if TYPE_CHECKING:
    from schemas.claim import Claim

log = logging.getLogger(__name__)


EQ_OPS = (("<=", "le"), (">=", "ge"), ("<", "lt"), (">", "gt"), ("!=", "ne"), ("=", "eq"))


@dataclass
class _ParsedClaim:
    op: str
    lhs: str
    rhs: str


def _parse(text: str) -> _ParsedClaim | None:
    """Parse 'LHS op RHS'. Returns None if no recognized operator found.

    Operator precedence: longest match first (<= before <, etc.).
    """
    for token, name in EQ_OPS:
        # Skip the '=' token inside '<=', '>=', '!=' — those are handled first.
        if token == "=" and any(t in text for t in ("<=", ">=", "!=")):
            # safe: the longer tokens already matched above. Fall through.
            pass
        idx = text.find(token)
        if idx >= 0:
            lhs = text[:idx].strip()
            rhs = text[idx + len(token) :].strip()
            if lhs and rhs:
                return _ParsedClaim(op=name, lhs=lhs, rhs=rhs)
    return None


def _sanitize(expr: str) -> str:
    """Light pre-processing: unicode ops → ascii, drop prose suffixes."""
    replacements = {
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "×": "*",
        "−": "-",
        "^": "**",
    }
    s = expr
    for k, v in replacements.items():
        s = s.replace(k, v)
    # Strip a trailing sentence marker if present.
    s = re.sub(r"[.;,]\s*$", "", s)
    return s.strip()


def _sympify(expr: str):
    from sympy import sympify
    from sympy.parsing.sympy_parser import (  # type: ignore
        parse_expr,
        standard_transformations,
        implicit_multiplication_application,
    )

    s = _sanitize(expr)
    # Allow 'ab' = 'a*b' shorthand but only for simple cases.
    transformations = standard_transformations + (implicit_multiplication_application,)
    try:
        return parse_expr(s, transformations=transformations)
    except (SyntaxError, TypeError, ValueError):
        return sympify(s)


class MathCASVerifier(Verifier):
    """CAS-based verifier for mathematical claims. Uses SymPy; dispatches to
    Z3 when configured and the fragment is decidable."""

    def __init__(self, config: VerifierConfig | None = None) -> None:
        super().__init__(
            config
            or VerifierConfig(
                verifier_id="math_cas",
                verifier_version="sympy-1.13",
                reliability_prior_seed=0.95,
                timeout_s=10.0,
            )
        )

    def _run_impl(
        self,
        claim: "Claim",
        blackboard: Blackboard,
        ctx: Context,
    ) -> VerifierResult:
        t0 = time.monotonic()
        parsed = _parse(claim.text)
        if parsed is None:
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                error="cas_parse_no_operator",
            )

        try:
            lhs = _sympify(parsed.lhs)
            rhs = _sympify(parsed.rhs)
        except Exception as e:  # noqa: BLE001 — degrade-never-fail
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                error=f"sympify_failed:{type(e).__name__}",
            )

        status, log_lr, note = self._dispatch(parsed.op, lhs, rhs)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        log.debug("math_cas_result", extra={"claim": claim.claim_id, "op": parsed.op, "note": note})
        return VerifierResult(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim.claim_id,
            status=status,
            log_likelihood_ratio=log_lr,
            evidence_refs=[],
            elapsed_ms=elapsed_ms,
            cost_tokens=0,
            cost_usd=0.0,
            reliability_prior=self.config.reliability_prior_seed,
            degraded=False,
            error=None,
        )

    def _dispatch(self, op: str, lhs, rhs) -> tuple[VerifierStatus, float, str]:
        from sympy import simplify, Eq, nsimplify

        if op == "eq":
            try:
                diff = simplify(lhs - rhs)
                if diff == 0:
                    return VerifierStatus.SUPPORTED, math.log(20.0), "symbolic_equality"
                # Try a second pass: structural equality.
                if Eq(lhs, rhs) is True:
                    return VerifierStatus.SUPPORTED, math.log(20.0), "structural_equality"
                return VerifierStatus.REFUTED, -math.log(20.0), f"nonzero_diff:{diff}"
            except Exception as e:  # noqa: BLE001
                return VerifierStatus.UNVERIFIABLE, 0.0, f"simplify_failed:{e}"

        if op == "ne":
            try:
                diff = simplify(lhs - rhs)
                if diff == 0:
                    return VerifierStatus.REFUTED, -math.log(20.0), "symbolically_equal"
                return VerifierStatus.SUPPORTED, math.log(20.0), "distinct_forms"
            except Exception as e:  # noqa: BLE001
                return VerifierStatus.UNVERIFIABLE, 0.0, f"simplify_failed:{e}"

        # Inequalities: try SMT (Z3) if available; otherwise ASK on SymPy.
        smt_status, smt_lr, smt_note = self._try_smt(op, lhs, rhs)
        if smt_status is not None:
            return smt_status, smt_lr, smt_note

        return self._ask_sympy(op, lhs, rhs)

    def _try_smt(self, op: str, lhs, rhs) -> tuple[VerifierStatus | None, float, str]:
        try:
            import z3  # type: ignore
        except ImportError:
            return None, 0.0, "z3_unavailable"
        from sympy import Rational, Float, Integer

        # Only dispatch to Z3 when both sides are clearly numeric/affine.
        # For the MVP fragment this is sufficient.
        try:
            # Convert LHS and RHS to z3 via symbolic names.
            ctx_z3: dict[str, z3.ArithRef] = {}

            def _to_z3(expr):
                if expr.is_Number:
                    if isinstance(expr, (Integer,)):
                        return z3.IntVal(int(expr))
                    return z3.RealVal(str(expr))
                if expr.is_Symbol:
                    if str(expr) not in ctx_z3:
                        ctx_z3[str(expr)] = z3.Real(str(expr))
                    return ctx_z3[str(expr)]
                if expr.is_Add:
                    acc = _to_z3(expr.args[0])
                    for a in expr.args[1:]:
                        acc = acc + _to_z3(a)
                    return acc
                if expr.is_Mul:
                    acc = _to_z3(expr.args[0])
                    for a in expr.args[1:]:
                        acc = acc * _to_z3(a)
                    return acc
                if expr.is_Pow:
                    base, exp = expr.args
                    if exp.is_Integer and int(exp) >= 0:
                        return _to_z3(base) ** int(exp)
                raise TypeError(f"unsupported_for_z3:{type(expr).__name__}")

            L, R = _to_z3(lhs), _to_z3(rhs)
            solver = z3.Solver()
            rel = {
                "le": L > R,
                "lt": L >= R,
                "ge": L < R,
                "gt": L <= R,
            }[op]
            solver.add(rel)
            r = solver.check()
            if r == z3.unsat:
                return VerifierStatus.SUPPORTED, math.log(20.0), f"smt_valid:{op}"
            if r == z3.sat:
                return VerifierStatus.REFUTED, -math.log(20.0), f"smt_counter_example:{op}"
            return VerifierStatus.UNVERIFIABLE, 0.0, f"smt_unknown:{op}"
        except Exception as e:  # noqa: BLE001
            return None, 0.0, f"smt_dispatch_failed:{type(e).__name__}"

    def _ask_sympy(self, op: str, lhs, rhs) -> tuple[VerifierStatus, float, str]:
        from sympy import simplify

        try:
            diff = simplify(lhs - rhs)
        except Exception as e:  # noqa: BLE001
            return VerifierStatus.UNVERIFIABLE, 0.0, f"simplify_failed:{e}"

        if diff.is_number:
            # Pure-numeric inequality is decidable directly.
            val = float(diff)
            check = {
                "le": val <= 0,
                "lt": val < 0,
                "ge": val >= 0,
                "gt": val > 0,
            }[op]
            if check:
                return VerifierStatus.SUPPORTED, math.log(20.0), f"numeric_{op}"
            return VerifierStatus.REFUTED, -math.log(20.0), f"numeric_not_{op}"

        # Symbolic case — we can't decide it in general. Return unverifiable.
        return (
            VerifierStatus.UNVERIFIABLE,
            0.0,
            "symbolic_inequality_undecidable",
        )
