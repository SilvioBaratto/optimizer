"""What the FA screen reads for one choice, on a worker thread.

:func:`read_choice` reads the stored groups of the listing (so the chips can grey what
it lacks) and then the one table the chosen mode shows: a statement or the valuation
panel, the forward estimates or the earnings surprises. It goes through ``fund.observe``
only, so the view holds no SQL or ORM. A mode reads exactly one table: the statement
modes never read estimates and the forward modes never read a statement.

At module scope this imports the stdlib, the pure modules of the screen and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from fund import observe
from fund.tui._views.fa_model import FaData, FaMode

if TYPE_CHECKING:
    from portopt_db.instrument_views import (
        EstimatesView,
        StatementTable,
        SurprisesView,
    )
    from sqlalchemy.orm import Session

    from fund.tui._views.fa_model import FaState

__all__ = ["read_choice"]


def read_choice(
    session: Session, symbol: str, choice: FaState
) -> observe.InstrumentRead[Any]:
    """Read the groups a listing stores and the table one choice shows.

    Args:
        session: A short read-only session, rolled back by the caller.
        symbol: The linked symbol, exactly as handed over.
        choice: The mode and period to read, as they stood when the read was started.

    Returns:
        The read of the choice with its view replaced by a :class:`FaData` that holds
        the table of the mode and the stored groups; for a listing with none, its
        instrument type too. The status and the names are those of the table read, so a
        forward mode with nothing stored comes back ``NO_DATA``. An unknown symbol comes
        back as the overview read, with no view.
    """
    overview = observe.statement_overview(session, symbol)
    if overview.status is observe.InstrumentStatus.NO_INSTRUMENT:
        return overview
    stored = overview.view or ()
    table: StatementTable | None = None
    estimates: EstimatesView | None = None
    surprises: SurprisesView | None = None
    answer: observe.InstrumentRead[Any] = overview
    statement_args = choice.statement_args()
    if statement_args is not None:
        answer = observe.instrument_statement(session, symbol, *statement_args)
        table = answer.view
    elif choice.mode is FaMode.ESTIMATES:
        answer = observe.instrument_estimates(session, symbol)
        estimates = answer.view
    else:
        answer = observe.instrument_surprises(session, symbol)
        surprises = answer.view
    fa_read = FaData(
        table=table,
        overview=stored,
        instrument_type=None if stored else _instrument_type(session, symbol),
        estimates=estimates,
        surprises=surprises,
    )
    return dataclasses.replace(answer, view=fa_read)


def _instrument_type(session: Session, symbol: str) -> str | None:
    profile = observe.instrument_profile(session, symbol)
    return None if profile.view is None else profile.view.instrument_type
