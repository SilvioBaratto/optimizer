"""The optimiser settings a fund run and the cockpit share.

Validates ``fund.tools.optimize.profile_constraints`` and ``profile_config``, and
``fund.tools.candidates.candidate_config``.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
from _fund_fakes import make_constraint_set
from optimizer.optimization import MeanRiskConfig

from fund.agents.toolsets import _optimizer_constraints
from fund.schemas.constraint_set import UniverseFilters
from fund.tools._base import per_period_rate
from fund.tools.candidates import candidate_config
from fund.tools.optimize import profile_config, profile_constraints

_ANNUAL_RATE = 0.04
_DAILY_PERIODS = 252
_POSITION_CAP = 0.4
_L1_PENALTY = 0.01
_L2_PENALTY = 0.02


def test_profile_constraints_are_what_the_run_passes() -> None:
    constraint_set = make_constraint_set().model_copy(
        update={
            "risk_free_rate": _ANNUAL_RATE,
            "universe_filters": UniverseFilters(max_position_cap=_POSITION_CAP),
        }
    )

    constraints = profile_constraints(constraint_set)

    assert constraints == _optimizer_constraints(constraint_set)


def test_profile_config_compounds_the_risk_free_rate() -> None:
    constraint_set = make_constraint_set().model_copy(
        update={"risk_free_rate": _ANNUAL_RATE}
    )

    config = profile_config(constraint_set, _DAILY_PERIODS)

    assert config.risk_free_rate == per_period_rate(_ANNUAL_RATE, _DAILY_PERIODS)


def test_candidate_config_for_min_risk_drops_the_penalties() -> None:
    shared = replace(MeanRiskConfig(), l1_coef=_L1_PENALTY, l2_coef=_L2_PENALTY)

    config = candidate_config("min_risk", pd.DataFrame(), shared)

    assert isinstance(config, MeanRiskConfig)
    assert config.l1_coef == config.l2_coef == 0.0
