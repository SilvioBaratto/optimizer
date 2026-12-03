"""System prompts for the five fund-agent roles (PM + four subagents).

The PM/orchestrator and its four subagents (economist → allocator → risk →
executor) each run under an English, plain-string system prompt living in
``fund/agents/prompts.py`` (no ``deepagents`` / ``langchain`` import — the prompts
stay a cheap, agent-stack-free text layer; the agent is assembled in
``agents/graph.py``).

These tests assert the prompt contract:

* every role prompt is a non-empty English string that states the **load-bearing
  rule** — the LLM chooses structured inputs, the optimizer computes the weights,
  and no agent ever emits a weight;
* each prompt names its own tools/skills;
* the **PM** names the fixed delegation order, the **blocking** risk gate, and the
  **round cap** (→ finalised incomplete with no ticket and no escalation tool);
* the **risk** checker reports pass/fail with explicit violations and hard-blocks a
  risk-limit/ESG/validation breach;
* the **executor** treats ``place_orders`` as paper-only, next-close, idempotent,
  HITL-gated, and never fabricates weights;
* ``__all__`` exports all six prompts.
"""

from __future__ import annotations

import re

import pytest

from fund.agents import prompts
from fund.agents.prompts import (
    ALLOCATOR_SYSTEM_PROMPT,
    ECONOMIST_SYSTEM_PROMPT,
    EXECUTOR_SYSTEM_PROMPT,
    PM_SYSTEM_PROMPT,
    PROFILER_SYSTEM_PROMPT,
    RISK_SYSTEM_PROMPT,
    THEORY_CONSULTATION_PROTOCOL,
)

_ROLE_PROMPTS = {
    "PM_SYSTEM_PROMPT": PM_SYSTEM_PROMPT,
    "ECONOMIST_SYSTEM_PROMPT": ECONOMIST_SYSTEM_PROMPT,
    "ALLOCATOR_SYSTEM_PROMPT": ALLOCATOR_SYSTEM_PROMPT,
    "RISK_SYSTEM_PROMPT": RISK_SYSTEM_PROMPT,
    "EXECUTOR_SYSTEM_PROMPT": EXECUTOR_SYSTEM_PROMPT,
}

# The profiler (step 0) is bound by the same theory-consultation rule as the five
# orchestration roles, so it joins them for the consultation-protocol checks.
_ALL_SIX_PROMPTS = {**_ROLE_PROMPTS, "PROFILER_SYSTEM_PROMPT": PROFILER_SYSTEM_PROMPT}


def test_every_role_prompt_is_a_substantial_english_string():
    for name, prompt in _ROLE_PROMPTS.items():
        assert isinstance(prompt, str), name
        assert len(prompt) > 200, name
        assert "you" in prompt.lower(), name


def test_every_role_prompt_states_the_load_bearing_rule():
    # Load-bearing invariant (whole architecture): the LLM chooses structured
    # inputs; the optimizer computes weights; no agent ever emits a weight.
    for name, prompt in _ROLE_PROMPTS.items():
        lower = prompt.lower()
        assert "optimizer" in lower, name
        assert "weight" in lower, name
        assert "never" in lower, name


def test_pm_prompt_names_the_fixed_delegation_order():
    lower = PM_SYSTEM_PROMPT.lower()
    assert "economist → allocator → risk → executor" in lower
    # Delegation is via the built-in ``task`` tool.
    assert "task" in lower
    assert "fund-orchestration" in lower


def test_pm_prompt_marks_risk_as_a_blocking_gate():
    lower = PM_SYSTEM_PROMPT.lower()
    assert "blocking" in lower
    assert "gate" in lower


def test_pm_prompt_explains_how_to_treat_standing_directives():
    lower = " ".join(PM_SYSTEM_PROMPT.lower().split())
    assert "standing directives" in lower
    assert "never relax" in lower


def _flat(text: str) -> str:
    return " ".join(text.lower().replace("`", "").split())


def test_pm_prompt_has_an_eligible_universe_section_modelled_on_the_directives():
    section = _flat(_pm_section("Eligible universe"))

    assert "run instruction" in section or "instruction lists" in section
    assert "verbatim" in section
    assert "never propose" in section
    assert "allocator" in section and "economist" in section


def test_pm_allocator_bullet_scopes_the_candidates_to_the_eligible_universe():
    bullet = re.search(r"\*\*allocator\*\*(.*?)\n3\.", PM_SYSTEM_PROMPT, re.S)
    assert bullet
    flat = _flat(bullet.group(1))

    assert "pre-select" in flat
    assert "eligible universe" in flat


def test_allocator_prompt_takes_the_whole_eligible_universe_instead_of_paging():
    flat = _flat(ALLOCATOR_SYSTEM_PROMPT)

    assert "if the instruction lists an eligible universe" in flat
    assert "returns exactly that set" in flat
    assert "do not sample by sector" in flat
    # The market-cap paging and sector choice only apply without an allowlist.
    assert "without an eligible universe" in flat
    assert "refuse" in flat


def test_economist_prompt_keeps_proposals_inside_the_eligible_universe():
    flat = _flat(ECONOMIST_SYSTEM_PROMPT)

    assert "eligible universe" in flat
    assert "any ticker" in flat
    assert "get_prices" in flat and "get_regime_stats" in flat
    assert "must not propose" in flat


def test_subagent_descriptions_mention_the_eligible_universe():
    from fund.agents import graph

    for description in (graph._ECONOMIST_DESCRIPTION, graph._ALLOCATOR_DESCRIPTION):
        assert "eligible universe" in _flat(description)
    assert "pre-select" in graph._ALLOCATOR_DESCRIPTION.lower()


def test_pm_prompt_respects_the_round_cap():
    lower = PM_SYSTEM_PROMPT.lower()
    assert "round" in lower
    assert "incomplete" in lower


def _pm_section(heading: str) -> str:
    """The lowercased body of one ``## heading`` section of the PM prompt."""
    return PM_SYSTEM_PROMPT.split(f"## {heading}")[1].split("\n## ")[0].lower()


def test_pm_round_cap_does_not_promise_a_hitl_checkpoint():
    # The PM's only gated tool is place_orders (it commits the latest optimizer
    # weights); telling it to "surface the open issue through the HITL gate" on the
    # cap can only be obeyed by calling place_orders, which asks the adviser to
    # approve a ticket for weights the risk gate may have blocked.
    section = _pm_section("Respect the round cap")

    assert "hitl" not in section
    assert "automatically" in section
    assert "place_orders" in section  # told not to use it as an escalation


@pytest.mark.criterion("REQ-FUND-052")
def test_pm_prompt_calls_place_orders_only_after_the_risk_gate_reported():
    """Validates fund.agents.prompts.PM_SYSTEM_PROMPT: the PM calls ``place_orders``
    once, after the risk gate, so the user chooses, and never chooses itself."""
    section = _pm_section("The user chooses at the gate")

    assert "only after the risk gate" in section
    assert "the user chooses" in section
    assert "never choose" in section


@pytest.mark.criterion("REQ-FUND-052")
def test_risk_prompt_says_the_check_reads_a_candidate_and_records_nothing():
    """Validates fund.agents.prompts.RISK_SYSTEM_PROMPT: ``risk_check`` takes a
    candidate id of the latest set, never weights, and records nothing, so the risk
    officer cannot relay a retyped vector or clear a ticket by itself."""
    flat = " ".join(RISK_SYSTEM_PROMPT.lower().split())

    assert "risk_check(candidate_id)" in flat
    assert "latest candidate set" in flat
    assert "takes the id, never weights" in flat
    assert "records nothing" in flat


@pytest.mark.criterion("REQ-FUND-052")
def test_pm_prompt_explains_how_to_read_a_user_directive():
    """Validates fund.agents.prompts.PM_SYSTEM_PROMPT: a ``respond`` barge-in reaches
    the PM as the ``place_orders`` tool result opening ``USER DIRECTIVE``, so the
    prompt must say that is a steer, not a placed order: ``place_orders`` was not
    executed, and the PM gates again."""
    lower = " ".join(PM_SYSTEM_PROMPT.lower().replace("`", "").split())
    assert "user directive" in lower
    assert "not executed" in lower
    assert "place_orders again" in lower
    assert "never reply that an order was placed" in lower


def test_economist_prompt_names_its_tools_and_skills():
    lower = ECONOMIST_SYSTEM_PROMPT.lower()
    assert "get_macro_series" in lower
    assert "get_prices" in lower
    assert "macro-regime-read" in lower
    assert "views-construction" in lower


def _tool_bullet(prompt: str, tool: str) -> str:
    """The prompt's ``- `tool` — ...`` bullet, up to the next bullet or blank line."""
    start = prompt.index(f"- `{tool}`")
    end = prompt.index("\n\n", start)
    next_bullet = prompt.find("\n- `", start + 1)
    return prompt[start : min(end, next_bullet) if next_bullet != -1 else end]


def test_economist_prompt_describes_only_what_get_prices_returns():
    # get_prices returns a bounded per-ticker statistics block, never the raw price
    # matrix, so the prompt must name those figures and must not promise more.
    bullet = _tool_bullet(ECONOMIST_SYSTEM_PROMPT, "get_prices").lower()

    for figure in ("last close", "realised volatility", "drawdown"):
        assert figure in bullet
    assert "history" not in bullet


@pytest.mark.criterion("REQ-FUND-052")
def test_allocator_prompt_names_its_tools_and_skills():
    """Validates fund.agents.prompts.ALLOCATOR_SYSTEM_PROMPT: it names the tools the
    allocator binds, ``compute_candidates`` instead of the single optimizer."""
    lower = ALLOCATOR_SYSTEM_PROMPT.lower()
    assert "list_universe" in lower
    assert "universe_filter" in lower
    assert "estimate_moments" in lower
    assert "compute_candidates" in lower
    assert "optimize_portfolio" not in lower
    assert "universe-preselection" in lower
    assert "optimization-objective-map" in lower


@pytest.mark.criterion("REQ-FUND-052")
def test_prompts_do_not_claim_views_feed_the_optimizer_prior():
    # ``compute_candidates`` takes only the ConstraintSet; no tool builds a
    # Black-Litterman prior from the economist's ViewSet.
    """Validates fund.agents.prompts."""
    for prompt in (ECONOMIST_SYSTEM_PROMPT, ALLOCATOR_SYSTEM_PROMPT):
        flat = " ".join(prompt.lower().split())
        assert "turn them into a prior" not in flat
        assert "views as the prior" not in flat


def test_risk_prompt_reports_pass_fail_with_explicit_violations():
    lower = RISK_SYSTEM_PROMPT.lower()
    assert "pass" in lower
    assert "fail" in lower
    assert "violation" in lower
    assert "risk_check" in lower
    assert "backtest" in lower
    assert "risk-limits-check" in lower


@pytest.mark.criterion("REQ-FUND-052")
def test_risk_prompt_hard_blocks_a_risk_limit_esg_or_validation_breach():
    """Validates fund.agents.prompts.RISK_SYSTEM_PROMPT: a breach of the user's risk
    limits, an ESG exclusion or a validation failure is a hard block, named without
    the suitability framing."""
    lower = RISK_SYSTEM_PROMPT.lower()
    assert "hard" in lower and "block" in lower
    assert "risk limits" in lower
    assert "mifid" not in lower
    assert "esg" in lower
    assert "validation" in lower


def test_executor_prompt_describes_paper_orders_semantics():
    lower = EXECUTOR_SYSTEM_PROMPT.lower()
    assert "place_orders" in lower
    assert "paper" in lower
    assert "next" in lower and "close" in lower
    assert "idempotent" in lower
    assert "rebalancing-execution" in lower


def test_pm_prompt_hands_the_executor_the_current_holdings():
    # The executor's one tool reads the candidate set, not the holdings, so the PM is
    # the only agent that can read the current holdings and it must pass them on.
    assert "get_portfolio_history" in PM_SYSTEM_PROMPT
    assert "current_holdings" in PM_SYSTEM_PROMPT


def test_executor_prompt_takes_the_current_holdings_from_the_pm():
    lower = EXECUTOR_SYSTEM_PROMPT.lower()
    assert "current_holdings" in lower
    assert "orchestrator" in lower


def test_executor_prompt_reads_the_candidate_weights_with_get_candidates():
    flat = " ".join(EXECUTOR_SYSTEM_PROMPT.lower().split())
    assert "`get_candidates`" in flat
    assert "bind no tool" not in flat
    assert "task instructions carry the candidates" not in flat
    # The one tool is read-only and carries the weights through unchanged.
    assert "read-only" in flat
    assert "unchanged" in flat


def test_executor_prompt_asks_for_the_allocator_when_there_is_no_stored_set():
    flat = " ".join(EXECUTOR_SYSTEM_PROMPT.lower().split())
    assert "`get_candidates` returns no set" in flat
    assert "run the allocator" in flat


def test_pm_prompt_never_copies_a_weight_into_a_brief():
    flat = " ".join(PM_SYSTEM_PROMPT.lower().split())
    assert "never copy a weight into a brief" in flat
    assert "get_candidates" in flat
    assert "with the candidates' weights" not in flat
    assert "it binds no tool" not in flat


def test_pm_prompt_hands_the_executor_the_no_trade_band():
    # The band is the mandate's drift threshold, stated in the run instruction; the
    # executor's one tool does not return it, so the PM must relay it.
    flat = " ".join(PM_SYSTEM_PROMPT.lower().split())
    assert "no-trade band" in flat
    assert "run instruction" in flat


def test_executor_prompt_takes_the_no_trade_band_from_the_pm():
    lower = EXECUTOR_SYSTEM_PROMPT.lower()
    assert "no-trade band" in lower
    assert "never infer" in lower or "never invent" in lower


def test_executor_prompt_forbids_fabricating_weights():
    lower = EXECUTOR_SYSTEM_PROMPT.lower()
    assert "fabricate" in lower
    assert "weight" in lower


def test_every_role_prompt_directs_to_the_staged_theory():
    # The second load-bearing principle (deep_agent roadmap, line 7): an agent must
    # consult the staged theory, not decide from parametric memory. Every role —
    # including the profiler — carries the consultation protocol.
    for name, prompt in _ALL_SIX_PROMPTS.items():
        assert THEORY_CONSULTATION_PROTOCOL in prompt, name
        lower = prompt.lower()
        # Points at the mounted tree and the openwiki entry map.
        assert "optimizer-theory/" in lower, name
        assert "openwiki" in lower, name
        # Tells the agent to navigate it with the filesystem tools.
        assert "read_file" in lower or "grep" in lower, name


def test_theory_protocol_forbids_writing_under_the_theory_tree():
    lower = THEORY_CONSULTATION_PROTOCOL.lower()
    # Read-only: the tree is reference, never edited.
    assert "read-only" in lower
    assert "never" in lower and "write_file" in lower
    # Steers to the routing map first, then the raw chapters.
    assert "quickstart.md" in lower
    assert "docs/nn" in lower or "nn:line" in lower


def test_all_exports_the_six_prompts():
    expected = {
        "PROFILER_SYSTEM_PROMPT",
        "PM_SYSTEM_PROMPT",
        "ECONOMIST_SYSTEM_PROMPT",
        "ALLOCATOR_SYSTEM_PROMPT",
        "RISK_SYSTEM_PROMPT",
        "EXECUTOR_SYSTEM_PROMPT",
    }
    assert expected <= set(prompts.__all__)
    assert isinstance(PROFILER_SYSTEM_PROMPT, str)
