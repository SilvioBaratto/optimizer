"""Static validation of every deepagents skill.

For each ``skills/<dir>/`` it asserts the ``SKILL.md`` frontmatter shape, the
load-bearing rule, a non-empty ``reference.md``, that theory citations resolve to
real ``optimizer-theory/docs`` chapters, and that the skill routes to its expected
real ``@tool``s. No model, no DB, and no optimizer import at module scope
(``__all__`` is read via AST); the few tests that check a skill against the real
bound tool or optimizer API import them inside the test body.
"""

from __future__ import annotations

import ast
import datetime as dt
import re
import uuid
from pathlib import Path

import pytest
import yaml

_FUND_ROOT = Path(__file__).resolve().parents[2]  # …/fund
_FUND_SRC = _FUND_ROOT / "src" / "fund"
_SKILLS_DIR = _FUND_SRC / "skills"
_THEORY_DOCS = _FUND_ROOT.parent / "optimizerwiki" / "docs"
_TOOLSETS_SRC = _FUND_SRC / "agents" / "toolsets.py"

# deepagents built-in tools a skill body may legitimately name.
_BUILTINS = frozenset(
    {
        "task",
        "read_file",
        "write_file",
        "edit_file",
        "ls",
        "glob",
        "grep",
        "write_todos",
    }
)

# The real @tools; kept in sync with fund.tools.__all__ by a test below.
# ``get_recent_events`` / ``get_portfolio_history`` are the Phase-4 history tools
# (economist / orchestrator) — available but not mandated by any skill prompt, so
# they are absent from ``_EXPECTED_TOOLS``.
_REAL_TOOLS = frozenset(
    {
        "get_candidates",
        "get_prices",
        "get_macro_series",
        "get_recent_events",
        "get_regime_stats",
        "list_universe",
        "estimate_moments",
        "compute_candidates",
        "universe_filter",
        "risk_check",
        "backtest",
        "place_orders",
        "get_portfolio_history",
    }
)

# Tools each skill MUST reference (positive routing check). Empty = no mandatory
# tool (the skill emits a schema / calls a deterministic mapping instead).
_EXPECTED_TOOLS: dict[str, frozenset[str]] = {
    "fund-orchestration": frozenset({"task"}),
    "mifid-profiling": frozenset(),
    "macro-regime-read": frozenset({"get_macro_series", "get_regime_stats"}),
    "views-construction": frozenset(),
    "universe-preselection": frozenset(
        {"list_universe", "universe_filter", "estimate_moments"}
    ),
    "optimization-objective-map": frozenset({"compute_candidates"}),
    "risk-limits-check": frozenset({"risk_check", "backtest"}),
    "rebalancing-execution": frozenset({"get_candidates", "place_orders"}),
}

_SKILL_DIRS = sorted(d.name for d in _SKILLS_DIR.iterdir() if d.is_dir())
_CITATION_RE = re.compile(r"^\d{2}:\d+(?:-\d+)?$")


def _frontmatter(text: str) -> dict[str, object]:
    """Parse the leading ``---`` YAML frontmatter block into a dict."""
    assert text.startswith("---\n"), "SKILL.md must open with a --- frontmatter block"
    _, fm, _body = text.split("---\n", 2)
    parsed = yaml.safe_load(fm)
    assert isinstance(parsed, dict)
    return parsed


def _read(name: str, fname: str) -> str:
    return (_SKILLS_DIR / name / fname).read_text(encoding="utf-8")


def _inline_code_spans(text: str) -> list[str]:
    return re.findall(r"`([^`]+)`", text)


def _tools_all_from_source() -> set[str]:
    """Read ``fund.tools.__all__`` via AST (no import → no optimizer)."""
    src = (_FUND_SRC / "tools" / "__init__.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
    raise AssertionError("fund/tools/__init__.py defines no __all__")


def _bound_tool_params(tool: str) -> list[str]:
    """Parameter names of the ``@tool`` that ``toolsets._bind_<tool>`` exposes.

    Read via AST so the check needs no optimizer import and tracks the schema the
    LLM actually sees (a skill documenting any other argument misleads it).
    """
    tree = ast.parse(_TOOLSETS_SRC.read_text(encoding="utf-8"))
    for binder in ast.walk(tree):
        if isinstance(binder, ast.FunctionDef) and binder.name == f"_bind_{tool}":
            for inner in ast.walk(binder):
                if isinstance(inner, ast.FunctionDef) and inner.name == tool:
                    return [a.arg for a in inner.args.args]
    raise AssertionError(f"toolsets.py binds no `{tool}` tool")


def _documented_call_args(text: str, tool: str) -> list[list[str]]:
    """Argument names of every inline ``tool(a, b)`` call form in ``text``."""
    calls = re.findall(rf"`{tool}\(([^`)]*)\)`", text)
    return [[a.strip() for a in call.split(",") if a.strip()] for call in calls]


# --- sanity: the test's own tables agree with the codebase --------------------


def test_expected_tools_table_is_a_subset_of_real_tools():
    for name, tools in _EXPECTED_TOOLS.items():
        assert tools <= (_REAL_TOOLS | _BUILTINS), f"{name}: unknown expected tool"


def test_real_tools_match_fund_tools_all():
    assert _tools_all_from_source() == _REAL_TOOLS


def test_every_skill_dir_is_in_the_expected_table():
    # Guards against an unregistered skill dir slipping past validation.
    assert set(_SKILL_DIRS) == set(_EXPECTED_TOOLS)


# --- per-skill validation -----------------------------------------------------


@pytest.mark.parametrize("name", _SKILL_DIRS)
def test_skill_md_frontmatter(name: str):
    fm = _frontmatter(_read(name, "SKILL.md"))
    assert fm.get("name") == name, "frontmatter name must equal the directory name"
    description = fm.get("description")
    assert isinstance(description, str) and len(description) > 40
    assert "when" in description.lower(), "description needs a routing cue"


@pytest.mark.parametrize("name", _SKILL_DIRS)
def test_skill_md_states_load_bearing_rule(name: str):
    lower = _read(name, "SKILL.md").lower()
    assert "never" in lower and "weight" in lower, "missing load-bearing rule"


@pytest.mark.parametrize("name", _SKILL_DIRS)
def test_reference_md_present_and_nonempty(name: str):
    assert _read(name, "reference.md").strip(), "reference.md must be non-empty"


@pytest.mark.parametrize("name", _SKILL_DIRS)
def test_theory_citations_resolve(name: str):
    text = _read(name, "SKILL.md") + "\n" + _read(name, "reference.md")
    citations = [t for t in _inline_code_spans(text) if _CITATION_RE.match(t)]
    for cite in citations:
        chapter = cite.split(":")[0]
        # The canonical docs are underscore-named (``00_introduction_and_scope.md``);
        # tolerate a legacy space-named tree so the check tracks the real filenames.
        assert list(_THEORY_DOCS.glob(f"{chapter}_*.md")) or list(
            _THEORY_DOCS.glob(f"{chapter} *.md")
        ), f"{name}: citation `{cite}` → no optimizer-theory/docs/{chapter}_*.md"


@pytest.mark.parametrize("name", _SKILL_DIRS)
def test_skill_references_expected_tools(name: str):
    body = _read(name, "SKILL.md")
    for tool in _EXPECTED_TOOLS[name]:
        assert tool in body, f"{name}: SKILL.md must reference tool `{tool}`"


# No tool builds a Black-Litterman prior from the economist's ViewSet (the views are
# recorded in the allocator's decision for the audit trail), so no skill the agents
# load may promise that the optimizer prices them.
_PHANTOM_VIEW_PRICING = (
    r"optimizer (folds|runs black-litterman|computes the posterior)",
    r"price[sd]? (the )?(views? )?into the (black-litterman )?(prior|posterior)",
    r"views? (as|into) the (prior|posterior)",
)


@pytest.mark.parametrize("name", _SKILL_DIRS)
def test_skills_do_not_claim_the_optimizer_prices_views(name: str):
    text = _read(name, "SKILL.md") + " " + _read(name, "reference.md")
    flat = " ".join(text.lower().split())
    for pattern in _PHANTOM_VIEW_PRICING:
        assert not re.search(pattern, flat), f"{name}: stale claim /{pattern}/"


# --- optimization-objective-map vs the code it documents ---------------------

_OBJECTIVE_MAP_SKILL = "optimization-objective-map"


def _section(text: str, heading: str) -> str:
    """Body of the ``## <heading>`` section, up to the next ``## `` heading."""
    match = re.search(
        rf"^## {re.escape(heading)}\s*\n(.*?)(?=^## |\Z)", text, re.DOTALL | re.M
    )
    assert match, f"no `## {heading}` section"
    return match.group(1)


# --- universe-preselection documents the surface the allocator really has ----

# Selection knobs no bound tool or ``PreSelectionConfig`` field implements: the filter
# has no ADV/price, factor or sector-cap input, so a skill presenting them as levers
# makes the LLM believe a screen ran. (The ESG and K&E instrument screens are real: the
# bound tool applies them from the ConstraintSet.)
_INERT_KNOB_RE = re.compile(
    r"liquidity|\bADV\b|factor[- ](?:score|tilt)|sector[- ]cap", re.IGNORECASE
)
_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|none|cannot|unavailable|absent|ignored)\b", re.IGNORECASE
)


@pytest.mark.parametrize("tool", ["universe_filter", "estimate_moments"])
def test_universe_preselection_calls_match_the_bound_tool_signature(tool: str):
    skill = _read("universe-preselection", "SKILL.md")
    reference = _read("universe-preselection", "reference.md")
    real = set(_bound_tool_params(tool))
    skill_calls = _documented_call_args(skill, tool)
    assert skill_calls, f"SKILL.md must show the `{tool}(...)` call form"
    for args in skill_calls + _documented_call_args(reference, tool):
        assert set(args) <= real, f"`{tool}({', '.join(args)})` vs real {sorted(real)}"


def test_universe_preselection_does_not_advertise_inert_selection_knobs():
    text = _read("universe-preselection", "SKILL.md") + "\n"
    text += _read("universe-preselection", "reference.md")
    for line in text.splitlines():
        if _INERT_KNOB_RE.search(line):
            assert _NEGATION_RE.search(line), f"presented as a live knob: {line!r}"


def _module_str_constant(path: Path, name: str) -> str:
    """Value of a module-level string constant, read via AST (no agent-stack import)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{path.name} defines no `{name}` string constant")


def _sentences(text: str) -> list[str]:
    """Soft-wrap-insensitive sentences, so a claim split over two lines stays whole."""
    return re.split(r"(?<=[.;])\s+", " ".join(text.split()))


def _bound_candidates_tool_args() -> set[str]:
    """Model-facing arg names of the allocator's real bound ``compute_candidates``."""
    from fund.agents.toolsets import RunContext, bind_toolset
    from fund.config import settings

    ctx = RunContext(
        session=None,  # type: ignore[arg-type]  # closure only inspected, never run
        asof=dt.date(2024, 1, 2),
        store=None,
        config=settings,
        run_id=uuid.uuid4(),
        portfolio_id=uuid.uuid4(),
    )
    tools = {t.name: t for t in bind_toolset("allocator", ctx)}
    return set(tools["compute_candidates"].args)


@pytest.mark.criterion("REQ-FUND-052")
def test_objective_map_skill_documents_the_real_candidates_call():
    """Validates the optimization-objective-map skill against
    fund.agents.toolsets.bind_toolset: every ``compute_candidates`` call it shows takes
    exactly the bound tool's model-facing arguments."""
    body = _read(_OBJECTIVE_MAP_SKILL, "SKILL.md")
    real_args = _bound_candidates_tool_args()
    calls = re.findall(r"compute_candidates\(([^)]*)\)", body)
    assert calls, "SKILL.md must show the compute_candidates call"
    for raw in calls:
        documented = {a.split("=")[0].strip() for a in raw.split(",") if a.strip()}
        assert documented == real_args, (
            f"SKILL.md calls compute_candidates({raw}) but the bound tool takes "
            f"{sorted(real_args)}"
        )


def test_objective_map_skill_states_what_the_tool_actually_applies():
    from fund.tools.optimize import _CONSTRAINT_FIELDS, _resolve_config

    body = _read(_OBJECTIVE_MAP_SKILL, "SKILL.md")
    applied = _resolve_config(None)
    assert applied.objective.name in body
    assert applied.risk_measure.name in body
    for field in _CONSTRAINT_FIELDS:
        assert field in body, f"SKILL.md must name the honoured bound `{field}`"


@pytest.mark.criterion("REQ-FUND-052")
def test_objective_map_procedure_does_not_instruct_knobs_the_tool_ignores():
    """Validates the optimization-objective-map skill."""
    procedure = _section(_read(_OBJECTIVE_MAP_SKILL, "SKILL.md"), "Procedure").lower()
    for knob in ("robust", "turnover"):
        assert knob not in procedure, (
            f"Procedure tells the allocator to apply `{knob}`, which "
            "compute_candidates never receives"
        )


def _objective_table_rows() -> list[tuple[set[str], str]]:
    """Rows of reference.md's objective table as ``(first-cell words, row text)``."""
    lines = _read(_OBJECTIVE_MAP_SKILL, "reference.md").splitlines()
    header = next(
        (
            i
            for i, line in enumerate(lines)
            if line.startswith("|") and "ConstraintSet.objective" in line
        ),
        None,
    )
    assert header is not None, "reference.md has no `ConstraintSet.objective` table"
    rows: list[tuple[set[str], str]] = []
    for line in lines[header + 2 :]:  # skip the header and its divider row
        if not line.startswith("|"):
            break
        first_cell = line.split("|")[1]
        rows.append((set(re.findall(r"[a-z_]+", first_cell)), line))
    return rows


def test_objective_map_reference_table_is_keyed_on_the_profile_objectives():
    from fund.schemas.enums import ObjectiveChoice

    keyed = set().union(*(words for words, _ in _objective_table_rows()))
    assert keyed == {o.value for o in ObjectiveChoice}


def test_objective_map_reference_table_matches_the_constraint_set_mapping():
    from fund.schemas.constraint_set import _OBJECTIVE_MAP

    rows = _objective_table_rows()
    for objective, target in _OBJECTIVE_MAP.items():
        matching = [text for words, text in rows if objective.value in words]
        assert len(matching) == 1, f"`{objective.value}` needs exactly one table row"
        assert target.upper() in matching[0], (
            f"`{objective.value}` row lacks {target.upper()}"
        )


def test_objective_map_skill_description_uses_the_profile_objective_names():
    from fund.schemas.enums import ObjectiveChoice

    description = str(
        _frontmatter(_read(_OBJECTIVE_MAP_SKILL, "SKILL.md"))["description"]
    )
    words = set(re.findall(r"[a-z_]+", description))
    for objective in ObjectiveChoice:
        assert objective.value in words
    for stale in ("min-risk", "max-utility", "max-ratio", "risk-budget"):
        assert stale not in description


_PYTHON_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _skeleton_resource() -> Path:
    """The factory-skeleton file that SKILL.md tells the allocator to open."""
    body = _read(_OBJECTIVE_MAP_SKILL, "SKILL.md")
    names = [
        span
        for span in _inline_code_spans(body)
        if re.fullmatch(r"factories\.\w+", span)
    ]
    assert len(names) == 1, f"SKILL.md should name exactly one skeleton file: {names}"
    return _SKILLS_DIR / _OBJECTIVE_MAP_SKILL / names[0]


def _skeleton_sections() -> list[tuple[str, list[str]]]:
    """``(heading, python blocks)`` for each ``## `` section holding code."""
    text = _skeleton_resource().read_text(encoding="utf-8")
    sections = re.findall(r"^## ([^\n]+)\n(.*?)(?=^## |\Z)", text, re.DOTALL | re.M)
    return [
        (heading, _PYTHON_BLOCK_RE.findall(body))
        for heading, body in sections
        if _PYTHON_BLOCK_RE.search(body)
    ]


def test_objective_map_factory_skeletons_equal_the_constraint_set_mapping():
    from fund.schemas.constraint_set import _OBJECTIVE_MAP, Bounds, ConstraintSet
    from fund.schemas.enums import Horizon, RiskMeasureChoice

    sections = [
        (heading, blocks) for heading, blocks in _skeleton_sections() if "→" in heading
    ]
    for objective, target in _OBJECTIVE_MAP.items():
        owners = [
            (heading, blocks)
            for heading, blocks in sections
            if objective.value in re.findall(r"[a-z_]+", heading.split("→")[0])
        ]
        assert len(owners) == 1, f"`{objective.value}` needs exactly one skeleton"
        heading, blocks = owners[0]
        assert target.upper() in heading
        assert len(blocks) == 1
        namespace: dict[str, object] = {
            "a_gamma": 3.0,
            "beta": 0.9,  # distinct from MeanRiskConfig's 0.95 default
            "cap": 0.25,
            "cardinality": None,
        }
        exec(compile(blocks[0], heading, "exec"), namespace)  # noqa: S102
        config = namespace["config"]
        expected = ConstraintSet(
            portfolio_id="p",
            base_currency="EUR",
            a_gamma=3.0,
            objective=objective,
            risk_measure=RiskMeasureChoice(config.risk_measure.value),
            beta=0.9,
            nu1=0.1,
            nu2=0.2,
            nu3=0.3,
            horizon=Horizon.MEDIUM,
            bounds=Bounds(max_weights=0.25),
            cardinality=None,
        ).to_mean_risk_config()
        assert config == expected, f"`{heading}` drifted from to_mean_risk_config()"


def test_objective_map_factory_skeletons_run_against_the_real_optimizer():
    import numpy as np

    skeletons = _skeleton_resource()
    blocks = _PYTHON_BLOCK_RE.findall(skeletons.read_text(encoding="utf-8"))
    assert len(blocks) >= 4, f"{skeletons.name} holds no runnable skeletons"
    for block in blocks:
        namespace: dict[str, object] = {
            "a_gamma": 3.0,
            "beta": 0.95,
            "cap": 0.25,
            # A cardinality cap needs a mixed-integer solver, which the default
            # config does not carry; the profiler leaves the cap unset too.
            "cardinality": None,
            "previous_weights": np.full(3, 1 / 3),
        }
        exec(compile(block, skeletons.name, "exec"), namespace)  # noqa: S102


def test_skill_local_file_references_resolve():
    for name in _SKILL_DIRS:
        text = _read(name, "SKILL.md")
        for span in _inline_code_spans(text):
            if re.fullmatch(r"[\w-]+\.(?:md|py)", span):
                assert (_SKILLS_DIR / name / span).is_file(), (
                    f"{name}: SKILL.md points at `{span}` which does not exist"
                )


# --- fund-orchestration: only promise what the PM can actually see -----------


def test_orchestration_reads_mandate_and_limits_from_the_run_instruction():
    # The ConstraintSet lives in the langgraph Store and no PM tool reads it, so a
    # skill that tells the PM to "read the ConstraintSet" invites invented limits.
    # The only legitimate source is the digest the run instruction carries.
    body = _read("fund-orchestration", "SKILL.md")

    assert "run instruction" in body
    assert "verbatim" in body
    assert "Confirm an active `ConstraintSet` exists" not in body


def _orchestration_round_cap_texts() -> dict[str, str]:
    skill = _read("fund-orchestration", "SKILL.md")
    reference = _read("fund-orchestration", "reference.md")
    step = re.search(r"3\. [^\n]*round cap.*?(?=\n4\.)", skill, re.DOTALL)
    guard = re.search(r"- Round cap[^\n]*(?:\n {2}[^\n]*)*", reference)
    assert step and guard
    return {"SKILL.md step 3": step.group(0), "reference.md guardrail": guard.group(0)}


def test_orchestration_round_cap_promises_no_hitl_checkpoint():
    # place_orders is the PM's only gated tool, so "raise a HITL checkpoint" at the
    # cap is only satisfiable by committing the latest (possibly risk-blocked)
    # weights; the harness finalises the run INCOMPLETE on its own.
    for where, text in _orchestration_round_cap_texts().items():
        assert "hitl" not in text.lower(), where
        assert "INCOMPLETE" in text, where


@pytest.mark.criterion("REQ-FUND-052")
def test_orchestration_forbids_place_orders_before_the_risk_gate_reports():
    """Validates the fund-orchestration skill: the PM calls ``place_orders`` only once
    the risk gate has reported on the latest candidate set, as the user's decision
    point, never to choose a candidate itself."""
    body = " ".join(_read("fund-orchestration", "SKILL.md").split())

    assert (
        "Never call `place_orders` until the risk gate has reported on the latest "
        "candidate set" in body
    )
    assert "the user chooses" in body


# --- risk gate: skills must match the tools' real (weight-free) signatures ----


@pytest.mark.criterion("REQ-FUND-052")
def test_orchestration_requires_a_fresh_risk_pass_after_each_allocator_run():
    """Validates the fund-orchestration skill: a new allocator run replaces the
    candidate set under review, so risk is delegated to again, and ``place_orders``
    places nothing without the user's choice."""
    body = " ".join(_read("fund-orchestration", "SKILL.md").split())

    assert "delegate to risk again" in body
    assert "places nothing without the user's choice" in body
    assert "whose newest recorded risk verdict is missing or failed" in body


_WEIGHT_FREE_TOOL_CALL_RE = re.compile(r"`(risk_check|backtest)\(([^)]*)\)`")
_CANDIDATE_ARG = "candidate_id"


@pytest.mark.criterion("REQ-FUND-052")
@pytest.mark.parametrize("name", _SKILL_DIRS)
def test_skills_call_risk_tools_without_a_weights_argument(name: str):
    """Validates every skill against fund.agents.toolsets.bind_toolset: ``risk_check``
    and ``backtest`` take a candidate id and never weights, so no skill tells the
    risk officer to relay (and round) a vector the gate must never trust."""
    text = _read(name, "SKILL.md") + "\n" + _read(name, "reference.md")

    for tool, args in _WEIGHT_FREE_TOOL_CALL_RE.findall(text):
        assert args.strip() == _CANDIDATE_ARG, (
            f"{name}: `{tool}({args})` takes only `{_CANDIDATE_ARG}`"
        )


@pytest.mark.criterion("REQ-FUND-052")
def test_risk_skill_checks_each_candidate_and_records_nothing():
    """Validates the risk-limits-check skill: it judges each candidate's audited
    weights by id, records no verdict and never chooses a candidate."""
    body = _read("risk-limits-check", "SKILL.md")
    flat = " ".join(body.split())

    assert f"`risk_check({_CANDIDATE_ARG})`" in body
    assert "audited" in body
    assert "It records nothing" in flat
    assert "never chooses between candidates" in flat


# --- executor inputs: one name for the band, and a source for current holdings ---


def test_skills_name_the_band_the_way_the_run_instruction_does():
    # The seed calls the mandate threshold "drift band (L1)". A skill that sends the
    # executor to "the profile's no-trade band" names a limit it is never shown.
    rebalancing = _read("rebalancing-execution", "SKILL.md")
    objective_map = _read("optimization-objective-map", "SKILL.md")

    assert "drift band (L1)" in rebalancing
    assert "drift band" in objective_map
    assert "no-trade band" not in rebalancing
    assert "no-trade band" not in objective_map


def test_executor_is_told_where_current_holdings_come_from():
    # The executor's one tool reads the candidate set, not the holdings, so the drift
    # test needs the holdings relayed: the PM reads them (get_portfolio_history) and
    # both skills must say so.
    orchestration = _read("fund-orchestration", "SKILL.md")
    rebalancing = _read("rebalancing-execution", "SKILL.md")

    for body in (orchestration, rebalancing):
        assert "current_holdings" in body
        assert "get_portfolio_history" in body


def test_executor_weights_come_from_get_candidates_never_from_a_brief():
    # The orchestrator's brief once carried the weights as retyped text and a garbled
    # copy ended a run. Every place that describes the executor's inputs says it
    # reads the stored set itself.
    orchestration = " ".join(_read("fund-orchestration", "SKILL.md").split())
    reference = _read("fund-orchestration", "reference.md")
    rebalancing = " ".join(_read("rebalancing-execution", "SKILL.md").split())
    executor_row = next(r for r in reference.splitlines() if "| executor |" in r)

    assert "`get_candidates`" in orchestration
    assert "never copy a weight into a brief" in orchestration
    assert "binds no tool" not in orchestration
    assert "get_candidates" in executor_row
    assert "none" not in executor_row.lower()
    assert "`get_candidates()`" in rebalancing
    assert "You bind no tool" not in rebalancing


# The allocator's system prompt is read on every run, the skill only on demand, so
# the prompt may not claim a screen the skill says is absent.
def test_allocator_prompt_does_not_claim_screens_the_filter_lacks():
    from fund.agents.prompts import ALLOCATOR_SYSTEM_PROMPT

    for sentence in _sentences(ALLOCATOR_SYSTEM_PROMPT):
        if _INERT_KNOB_RE.search(sentence):
            assert _NEGATION_RE.search(sentence), f"presented as applied: {sentence!r}"


def test_allocator_is_described_as_pre_selecting_handed_over_tickers():
    from fund.agents.prompts import ALLOCATOR_SYSTEM_PROMPT, PM_SYSTEM_PROMPT

    pm_bullet = re.search(r"\*\*allocator\*\*(.*?)\n3\.", PM_SYSTEM_PROMPT, re.S)
    assert pm_bullet, "PM prompt lost its allocator bullet"
    always_loaded = {
        "allocator prompt": ALLOCATOR_SYSTEM_PROMPT,
        "PM prompt bullet": pm_bullet.group(1),
        "graph description": _module_str_constant(
            _FUND_SRC / "agents" / "graph.py", "_ALLOCATOR_DESCRIPTION"
        ),
        "orchestration reference": next(
            row
            for row in _read("fund-orchestration", "reference.md").splitlines()
            if "| allocator |" in row
        ),
    }
    for label, text in always_loaded.items():
        assert "pre-select" in text.lower(), f"{label} still says the allocator filters"


def test_universe_preselection_missing_has_both_causes_and_is_not_dropped_by_hand():
    skill = _read("universe-preselection", "SKILL.md")
    # The load-bearing rule bars the LLM from dropping a ticker, so no procedure
    # step may tell it to; the tools already skip what they flag as ``missing``.
    assert re.search(r"never adds, drops or invents", skill)
    steps = re.split(r"^(?=\d+\. )", _section(skill, "Procedure"), flags=re.M)
    step = " ".join(next(s for s in steps if "`missing`" in s).split())
    assert "no instrument" in step and "no priced" in step, step
    assert "drop" not in step.lower(), step


def _flat_lower(text: str) -> str:
    return " ".join(text.lower().replace("`", "").split())


def test_universe_preselection_takes_the_whole_eligible_universe():
    for name in ("SKILL.md", "reference.md"):
        flat = _flat_lower(_read("universe-preselection", name))
        assert "eligible universe" in flat, name
    skill = _flat_lower(_read("universe-preselection", "SKILL.md"))
    assert "returns exactly" in skill
    assert "take all of it" in skill
    assert "do not sample by sector" in skill
    # Without an allowlist the sector choice and paging stay as they were.
    assert "without an eligible universe" in skill


def test_universe_preselection_says_the_tools_refuse_outside_names():
    flat = _flat_lower(_read("universe-preselection", "SKILL.md"))

    assert "outside the eligible universe" in flat


def test_fund_orchestration_relays_the_eligible_universe_block():
    skill = _flat_lower(_read("fund-orchestration", "SKILL.md"))
    reference = _flat_lower(_read("fund-orchestration", "reference.md"))

    assert "eligible universe" in skill
    assert "run instruction" in skill
    assert "verbatim" in skill
    assert "eligible universe" in reference


@pytest.mark.criterion("REQ-FUND-052")
def test_economist_skills_let_proxies_and_views_follow_the_eligible_universe():
    """Validates the macro-regime-read and views-construction skills: proxies need
    not be eligible, views stay inside the eligible universe and are labelled
    background context, no longer "advisory"."""
    macro = _flat_lower(_read("macro-regime-read", "SKILL.md"))
    views = _flat_lower(_read("views-construction", "SKILL.md"))

    assert "need not be eligible" in macro
    assert "eligible universe" in views
    assert "background context" in views


def test_risk_limits_skill_lists_the_eligibility_violation():
    skill = _read("risk-limits-check", "SKILL.md")

    assert "not_eligible" in skill


@pytest.mark.criterion("REQ-FUND-052")
def test_fund_orchestration_skill_documents_the_user_directive():
    """Validates the fund-orchestration skill: a ``USER DIRECTIVE`` result means
    ``place_orders`` was not executed, and the orchestrator gates again."""
    body = " ".join(
        _read("fund-orchestration", "SKILL.md").lower().replace("`", "").split()
    )
    assert "user directive" in body
    assert "not executed" in body
    assert "place_orders again" in body


# --- rebalancing-execution: the doc must match what the code does ------------


def test_rebalancing_execution_reference_documents_the_no_fill_bar_outcome():
    # The next-close fill needs a priced bar strictly after ``asof``; without one
    # ``place_orders`` writes no ticket and the approved run ends ``incomplete``.
    # The executor's reference must say so instead of implying the ticket always lands.
    text = _read("rebalancing-execution", "reference.md").lower()
    assert "no fill bar" in text
    assert "incomplete" in text
    assert "holdings" in text


def test_rebalancing_execution_does_not_claim_a_turnover_penalty():
    # ``optimize_portfolio`` is a plain long-only solve: no ``previous_weights``, no
    # ``transaction_costs``, and ``l1_coef`` is constant under long-only budget 1. A
    # skill that says the optimizer penalised turnover gives the adviser a false
    # rationale for a full-book ticket.
    for fname in ("SKILL.md", "reference.md"):
        assert "turnover penalty" not in _read("rebalancing-execution", fname).lower()
    skill = re.sub(r"\s+", " ", _read("rebalancing-execution", "SKILL.md")).lower()
    assert "no turnover control" in skill
    assert "full target book" in skill
    reference = re.sub(r"\s+", " ", _read("rebalancing-execution", "reference.md"))
    assert "no turnover term" in reference.lower()


# --- risk-limits-check/reference.md: one nu semantics shared with the profiler ---


def _theory_line(chapter: str, number: int) -> str:
    docs = sorted(_THEORY_DOCS.glob(f"{chapter}_*.md"))
    assert docs, f"no theory chapter {chapter}"
    lines = docs[0].read_text(encoding="utf-8").splitlines()
    return lines[number - 1] if 0 < number <= len(lines) else ""


@pytest.mark.parametrize(
    ("skill", "heading"),
    [
        ("risk-limits-check", "Drawdown ceilings (from loss capacity)"),
        ("mifid-profiling", "Drawdown tiers"),
    ],
)
def test_drawdown_citations_land_on_content(skill: str, heading: str):
    text = _read(skill, "reference.md")
    start = text.index(f"## {heading}")
    end = text.find("\n## ", start + 1)
    section = text[start : end if end != -1 else len(text)]
    cites = [t for t in _inline_code_spans(section) if _CITATION_RE.match(t)]
    assert cites, f"{skill}: the drawdown section must cite the theory"
    for cite in cites:
        chapter, _, span = cite.partition(":")
        first = int(span.split("-")[0])
        assert _theory_line(chapter, first).strip(), f"`{cite}` points at a blank line"


def test_risk_reference_nu_tiers_agree_with_the_profiler():
    # ``_nu_tiers`` emits escalating tiers on ONE loss tolerance L (0.5L / L / 1.5L).
    from fund.agents.profiler import _nu_tiers
    from fund.schemas.questionnaire import CapacityAnswers

    for loss in (0.10, 0.80):  # 0.80 exercises the 1.0 clamp
        tiers = _nu_tiers(CapacityAnswers(max_1yr_loss_pct=loss, buffer_months=6))
        assert tiers == pytest.approx((0.5 * loss, loss, min(1.5 * loss, 1.0)))
    reference = " ".join(_read("risk-limits-check", "reference.md").split())
    mifid = " ".join(_read("mifid-profiling", "reference.md").split())
    for text in (reference, mifid):
        assert "nu1 = 0.5" in text.replace("·", "*") or "nu1 = 0.5·L" in text
        assert "soft warning" in text and "hard ceiling" in text
        assert "absolute stop" in text
    assert "`C = 1`" in reference


# --- macro-regime-read: a `NN:line` citation must land in the section it names --

_PROSE_CITE_RE = re.compile(r"`(\d{2}:\d+)`\s*\(([^)]*)\)")
_UNCITED_COLUMNS = frozenset({"read as", "theory"})
# Every chapter the skill cites is about regimes, so the word cannot tell two
# sections of the same chapter apart.
_GENERIC_WORDS = frozenset({"regime"})


def _topic_words(text: str) -> set[str]:
    words = {w.rstrip("s") for w in re.findall(r"[a-z]{4,}", text.lower())}
    return words - _GENERIC_WORDS


def _section_heading(cite: str) -> str:
    """Title of the theory section that contains the cited ``NN:line``."""
    chapter, line = cite.split(":")
    (doc,) = _THEORY_DOCS.glob(f"{chapter}_*.md")
    lines = doc.read_text(encoding="utf-8").splitlines()
    assert 1 <= int(line) <= len(lines), f"`{cite}` is past the end of {doc.name}"
    for text in reversed(lines[: int(line)]):
        if re.match(r"#{1,6} ", text):
            return text.lstrip("# ")
    raise AssertionError(f"`{cite}` precedes every heading in {doc.name}")


def _described_citations(reference: str) -> list[tuple[str, str]]:
    """``(citation, topic)`` pairs from table rows and ``cite (topic)`` prose."""
    pairs: list[tuple[str, str]] = []
    prose: list[str] = []
    header: list[str] = []
    for raw in reference.splitlines():
        if not raw.startswith("|"):
            header = []
            prose.append(raw)
            continue
        cells = [c.strip() for c in raw.strip("|").split("|")]
        if not header:
            header = [c.lower() for c in cells]
            continue
        if set(raw) <= set("|- "):
            continue
        topic = " ".join(
            c for c, h in zip(cells, header, strict=True) if h not in _UNCITED_COLUMNS
        )
        row_cites = [m for c in cells for m in re.findall(r"`(\d{2}:\d+)`", c)]
        pairs += [(cite, topic) for cite in row_cites]
    pairs += _PROSE_CITE_RE.findall(" ".join(prose))
    return pairs


def test_macro_regime_read_citations_land_in_the_section_they_describe():
    reference = _read("macro-regime-read", "reference.md")
    pairs = _described_citations(reference)
    assert len(pairs) >= 10, "citation parser found too few `NN:line` references"
    wrong = [
        f"`{cite}` is under '{_section_heading(cite)}', not '{topic}'"
        for cite, topic in pairs
        if not _topic_words(topic) & _topic_words(_section_heading(cite))
    ]
    assert not wrong, "\n".join(wrong)
