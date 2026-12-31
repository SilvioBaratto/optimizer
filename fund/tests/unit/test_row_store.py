"""``fund.tui.row_store``: the optimiser rows kept in the LangGraph store.

The rows are the owner's own work. A record that cannot be read is reported and left
exactly as it is, and no store failure reaches the caller.
"""

from __future__ import annotations

import copy
import json
import logging
import threading
from dataclasses import replace
from typing import Any

import pytest
from _workspace_helpers import waited_until
from langgraph.store.memory import InMemoryStore
from test_list_store import RaisingStore
from test_tui_workspace import (
    _make_shell,
    shell_env,  # noqa: F401  (``rows_env``)
)

from fund.opt_rules import settings_of
from fund.opt_types import (
    MAX_ROWS,
    FrontierChoice,
    Optimiser,
    OptRow,
    SettingValue,
    starting_rows,
)
from fund.tui.app import ShellApp
from fund.tui.row_store import (
    RowStore,
    SavedRows,
    apply_row_change,
    read_saved_rows,
)

_NAMESPACE = ("workspace", "optimiser")
_KEY = "rows"

_SAMPLES: dict[str, SettingValue] = {
    "objective": "maximize_ratio",
    "risk_measure": "cvar",
    "risk_aversion": 2.5,
    "tail_level": 0.95,
    "floor": 0.02,
    "cap": 0.25,
    "most_names": 8,
    "sector_caps": (("Financial Services", 0.3), ("Energy", 0.1)),
    "sector_floors": (("Technology", 0.05),),
    "cost": 0.001,
    "holding_years": 2,
    "turnover": 0.1,
    "tracking_error": 0.04,
    "l1": 0.0,
    "l2": 0.01,
    "risk_free_rate": 0.02,
    "most_risk": 0.2,
    "least_return": -0.01,
    "returns_method": "shrunk",
    "risk_method": "graphical_lasso_cv",
    "views_method": "black_litterman",
    "views_start": "equilibrium",
    "mu_confidence": 0.9,
    "risk_uncertain": True,
    "budgets": (("AAA", 0.4), ("BRK-B", 0.1)),
    "radius": 5e-4,
    "similarity": "distance_correlation",
    "grouping": "single",
    "gamma": 0.7,
    "keep_monotonic": False,
    "inner_objective": "minimize_risk",
    "inner_measure": "variance",
    "outer_objective": "maximize_utility",
    "outer_measure": "semi_variance",
    "half_life": 30.0,
}

_HRP = OptRow(Optimiser.HRP, "HRP", starting="hrp")
_CAPPED = OptRow(
    Optimiser.MEAN_RISK,
    "Capped",
    (("cap", 0.2), ("objective", "maximize_ratio")),
)
_STACK = OptRow(Optimiser.STACKING, "Stack", members=(_HRP, _CAPPED))
_KEPT = SavedRows(
    (_HRP, _CAPPED, _STACK),
    FrontierChoice("cvar", (("cap", 0.1), ("sector_caps", (("Energy", 0.2),)))),
)


def _row_record(**changed: Any) -> dict[str, Any]:
    record = {
        "optimiser": "mean_risk",
        "label": "Capped",
        "settings": [["cap", 0.2]],
        "starting": None,
        "members": [],
    }
    return {**record, **changed}


def _record(*rows: dict[str, Any], **changed: Any) -> dict[str, Any]:
    record = {
        "version": 1,
        "rows": list(rows),
        "frontier": {"risk_measure": "variance", "limits": []},
    }
    return {**record, **changed}


def _without(record: dict[str, Any], field: str) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != field}


def _settings(*pairs: list[Any]) -> dict[str, Any]:
    return _record(_row_record(settings=list(pairs)))


def _frontier(**changed: Any) -> dict[str, Any]:
    return _record(frontier={"risk_measure": "variance", "limits": [], **changed})


_UNREADABLE: dict[str, Any] = {
    "a newer version": _record(version=2),
    "a version that is not a number": _record(version=True),
    "no version": _without(_record(), "version"),
    "no frontier": _without(_record(), "frontier"),
    "a field this version does not know": _record(extra=1),
    "rows that are not a list": _record(rows="hrp"),
    "a row that is not an object": _record(rows=["hrp"]),
    "a row with a field it does not know": _record(_row_record(weight=1)),
    "a row without a field": _record(_without(_row_record(), "members")),
    "a label that is not text": _record(_row_record(label=7)),
    "an empty label": _record(_row_record(label=" \x07 ")),
    "an unknown starting row": _record(_row_record(starting="max_sharpe")),
    "a starting row of another optimiser": _record(_row_record(starting="hrp")),
    "members on a row that is no stack": _record(_row_record(members=[_row_record()])),
    "an unknown member": _record(
        _row_record(
            optimiser="stacking",
            settings=[],
            members=[_row_record(optimiser="magic")],
        )
    ),
    "a setting the optimiser does not have": _settings(["gamma", 0.5]),
    "an unknown setting": _settings(["flor", 0.1]),
    "a setting given twice": _settings(["cap", 0.2], ["cap", 0.3]),
    "a pair that is text": _record(_row_record(settings=["ab"])),
    "a number typed as text": _settings(["cap", "0.2"]),
    "a number typed as a flag": _settings(["cap", True]),
    "a number that is not finite": _settings(["cap", float("inf")]),
    "a count that is a fraction": _settings(["most_names", 2.5]),
    "an unknown choice": _settings(["objective", "maximize_hope"]),
    "shares that are not pairs": _settings(["sector_caps", 0.3]),
    "a sector named twice": _settings(["sector_caps", [["A", 0.1], ["A", 0.2]]]),
    "a share typed as text": _settings(["sector_caps", [["A", "0.1"]]]),
    "an unknown frontier measure": _frontier(risk_measure="hope"),
    "an unknown frontier limit": _frontier(limits=[["objective", "maximize_ratio"]]),
    "more rows than fit": _record(*[_row_record()] * (MAX_ROWS + 1)),
}


def _holding(record: Any) -> InMemoryStore:
    store = InMemoryStore()
    store.put(_NAMESPACE, _KEY, copy.deepcopy(record))
    return store


def _stored(store: Any) -> Any:
    item = store.get(_NAMESPACE, _KEY)
    return None if item is None else item.value


def test_rows_come_back_as_saved() -> None:
    store = InMemoryStore()
    rows = RowStore(store)

    assert rows.save(_KEPT) is True

    assert rows.load() == _KEPT
    # The live store keeps JSON, which the in-memory one does not exercise by itself.
    store.put(_NAMESPACE, _KEY, json.loads(json.dumps(_stored(store))))
    assert rows.load() == _KEPT
    emptied = replace(_KEPT, rows=())
    assert rows.save(emptied) is True
    assert rows.load() == emptied


@pytest.mark.parametrize("optimiser", list(Optimiser))
def test_every_setting_of_every_optimiser_can_be_kept(optimiser: Optimiser) -> None:
    settings = tuple((key, _SAMPLES[key]) for key in settings_of(optimiser))
    kept = SavedRows((OptRow(optimiser, "All", settings),), FrontierChoice())
    rows = RowStore(InMemoryStore())

    assert rows.save(kept) is True

    assert rows.load() == kept


def test_no_record_gives_the_starting_rows() -> None:
    store = InMemoryStore()

    saved = RowStore(store).load()

    assert saved == SavedRows(starting_rows(), FrontierChoice(), readable=True)
    # Reading is not a write.
    assert _stored(store) is None


@pytest.mark.parametrize("name", list(_UNREADABLE))
def test_an_unreadable_record_is_reported_and_never_overwritten(name: str) -> None:
    record = _UNREADABLE[name]
    store = _holding(record)
    rows = RowStore(store)

    assert rows.load() == SavedRows((), FrontierChoice(), readable=False)
    assert rows.save(_KEPT) is False
    outcome = apply_row_change(store, lambda saved: pytest.fail("nothing to change"))

    assert outcome.refusal is not None and "cannot be read" in outcome.refusal
    assert outcome.saved is not None and outcome.saved.readable is False
    assert _stored(store) == record


def test_an_unknown_optimiser_makes_the_record_unreadable() -> None:
    record = _record(_row_record(), _row_record(optimiser="quantum"))
    store = _holding(record)

    saved = RowStore(store).load()

    assert saved is not None and saved.readable is False
    # Not the rows that could be read: saving those would drop the other.
    assert saved.rows == ()
    assert RowStore(store).save(_KEPT) is False
    assert _stored(store) == record


def test_what_was_read_from_an_unreadable_record_is_not_saved() -> None:
    store = InMemoryStore()

    assert RowStore(store).save(replace(_KEPT, readable=False)) is False

    assert _stored(store) is None


def test_a_row_that_could_not_be_read_back_is_not_saved() -> None:
    store = InMemoryStore()
    rows = RowStore(store)
    assert rows.save(_KEPT) is True
    before = _stored(store)
    misspelt = OptRow(Optimiser.MEAN_RISK, "Typo", (("flor", 0.1),))

    assert rows.save(SavedRows((misspelt,), FrontierChoice())) is False

    assert _stored(store) == before


def test_a_13th_row_is_refused() -> None:
    store = InMemoryStore()
    rows = RowStore(store)
    full = SavedRows((_CAPPED,) * MAX_ROWS, FrontierChoice())
    assert rows.save(full) is True

    one_more = replace(full, rows=(*full.rows, _HRP))

    assert rows.save(one_more) is False
    outcome = apply_row_change(store, lambda saved: one_more)
    assert outcome.refusal is not None and str(MAX_ROWS) in outcome.refusal
    assert outcome.saved == full
    assert rows.load() == full


def test_a_change_is_applied_to_what_the_store_holds_now() -> None:
    store = InMemoryStore()

    outcome = apply_row_change(
        store, lambda saved: replace(saved, rows=(*saved.rows, _CAPPED))
    )

    assert outcome.refusal is None
    assert outcome.saved is not None
    assert outcome.saved.rows == (*starting_rows(), _CAPPED)
    assert RowStore(store).load() == outcome.saved


def test_a_broken_store_does_not_raise(caplog: pytest.LogCaptureFixture) -> None:
    rows = RowStore(RaisingStore())

    with caplog.at_level(logging.WARNING, logger="fund.tui.row_store"):
        assert rows.load() is None
        assert rows.save(_KEPT) is False
        outcome = apply_row_change(RaisingStore(), lambda saved: _KEPT)

    assert outcome.refusal is not None and outcome.saved is None
    assert read_saved_rows(None) is None
    assert apply_row_change(None, lambda saved: _KEPT).saved is None
    assert caplog.records
    assert {record.levelno for record in caplog.records} == {logging.WARNING}
    assert "store down" in caplog.text


def test_a_change_that_fails_saves_nothing(caplog: pytest.LogCaptureFixture) -> None:
    store = InMemoryStore()

    def gone(saved: SavedRows) -> SavedRows:
        raise IndexError("the row is gone")

    with caplog.at_level(logging.WARNING, logger="fund.tui.row_store"):
        outcome = apply_row_change(store, gone)

    assert outcome.refusal is not None
    assert _stored(store) is None
    assert "the row is gone" in caplog.text


@pytest.fixture
def rows_env(request) -> Any:
    """A shell environment over an empty database and an in-memory store."""
    return request.getfixturevalue("shell_env")


def _toasts(app: ShellApp) -> str:
    return "\n".join(toast.message for toast in app._notifications)


class _ThreadRecordingStore(InMemoryStore):
    """A store that notes which thread touched the rows."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[threading.Thread] = []
        self.writes: list[threading.Thread] = []

    def get(self, namespace: tuple[str, ...], key: str, **options: Any) -> Any:
        if namespace == _NAMESPACE:
            self.reads.append(threading.current_thread())
        return super().get(namespace, key, **options)

    def put(
        self, namespace: tuple[str, ...], key: str, *args: Any, **options: Any
    ) -> None:
        if namespace == _NAMESPACE:
            self.writes.append(threading.current_thread())
        super().put(namespace, key, *args, **options)


@pytest.mark.asyncio
async def test_the_app_touches_the_rows_once_and_off_the_event_loop(
    rows_env: Any,
) -> None:
    store = rows_env.persistence.store = _ThreadRecordingStore()
    app = _make_shell(rows_env)
    async with app.run_test() as pilot:
        app.want_rows()
        app.want_rows()
        await waited_until(pilot, lambda: app.saved_rows is not None, "the rows")
        assert len(store.reads) == 1

        app.change_rows(lambda saved: replace(saved, rows=()))
        await waited_until(pilot, lambda: bool(store.writes), "the write")

    assert threading.current_thread() not in (*store.reads, *store.writes)


@pytest.mark.asyncio
async def test_the_app_reads_and_changes_the_rows(rows_env: Any) -> None:
    app = _make_shell(rows_env)
    async with app.run_test() as pilot:
        assert app.saved_rows is None
        app.want_rows()
        await waited_until(pilot, lambda: app.saved_rows is not None, "the rows")
        assert app.saved_rows == SavedRows(starting_rows(), FrontierChoice())
        assert app.rows_store_failed is False

        app.change_rows(lambda saved: replace(saved, rows=saved.rows[:1]))
        kept = SavedRows(starting_rows()[:1], FrontierChoice())
        await waited_until(pilot, lambda: app.saved_rows == kept, "the change")

        assert RowStore(rows_env.persistence.store).load() == kept
        app.row_results["key"] = object()  # type: ignore[assignment]
        app.forget_results()
        assert app.row_results == {}


@pytest.mark.asyncio
async def test_the_app_says_why_an_unreadable_record_is_not_changed(
    rows_env: Any,
) -> None:
    record = _record(version=2)
    rows_env.persistence.store.put(_NAMESPACE, _KEY, copy.deepcopy(record))
    app = _make_shell(rows_env)
    async with app.run_test() as pilot:
        app.want_rows()
        await waited_until(pilot, lambda: app.saved_rows is not None, "the rows")
        assert app.saved_rows is not None and app.saved_rows.readable is False
        assert app.rows_store_failed is False

        app.change_rows(lambda saved: _KEPT)
        await waited_until(pilot, lambda: "cannot be read" in _toasts(app), "a toast")

    assert _stored(rows_env.persistence.store) == record


@pytest.mark.asyncio
async def test_the_app_tells_a_failed_store_from_an_unreadable_record(
    rows_env: Any,
) -> None:
    rows_env.persistence.store = RaisingStore()
    app = _make_shell(rows_env)
    async with app.run_test() as pilot:
        app.want_rows()
        await waited_until(pilot, lambda: app.saved_rows is not None, "the rows")

        assert app.saved_rows is not None and app.saved_rows.readable is False
        assert app.rows_store_failed is True
