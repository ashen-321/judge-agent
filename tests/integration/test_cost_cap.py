"""Cost-cap test (§TEST STRATEGY item 11, v5).

A scripted runaway debate loop must be stopped by the per-verdict token cap
with abstention.reason = 'budget_exhausted'.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


def test_budget_exhausted_enum_and_template_exist():
    """Both the closed enum and the Jinja2 template must be present."""
    from schemas.verdict import AbstentionReason

    assert AbstentionReason.BUDGET_EXHAUSTED.value == "budget_exhausted"

    import pathlib

    template = (
        pathlib.Path(__file__).parent.parent.parent
        / "config"
        / "abstention_templates"
        / "budget_exhausted.j2"
    )
    assert template.exists(), "config/abstention_templates/budget_exhausted.j2 must exist"
    assert template.read_text().strip(), "budget_exhausted.j2 must not be empty"


def test_budget_hard_cap_is_2x_profile():
    """§OPERATIONS: per-verdict token cap = 2x profile token-budget SLO."""
    from judge.orchestrator import Budget

    b = Budget(token_budget=100_000)
    assert b.hard_token_cap == 200_000
    assert not b.exhausted()
    b.add_tokens(199_999)
    assert not b.exhausted()
    b.add_tokens(2)  # pushes over
    assert b.exhausted()


def test_runaway_loop_is_capped():
    """Simulated runaway debate loop: after hard_token_cap, exhausted() fires."""
    from judge.orchestrator import Budget

    b = Budget(token_budget=1_000)
    round_cost = 500
    cap_hit = False
    for _ in range(100):
        if b.exhausted():
            cap_hit = True
            break
        b.add_tokens(round_cost)
    assert cap_hit, "runaway loop failed to trip the hard cap"
