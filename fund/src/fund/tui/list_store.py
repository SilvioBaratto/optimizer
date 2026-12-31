"""Named instrument lists and their views, kept in the LangGraph store.

A list is the user's own working set, not fund data, so it follows the workspace
layouts (:mod:`fund.tui.workspace.store`): it lives in the LangGraph store and passes
through no ``fund.actions`` path or audit row.

The store is any object with the LangGraph ``put`` / ``get`` / ``search`` / ``delete``
methods, so importing this module pulls no ``langgraph``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, TypeVar

from fund.lab_types import InstrumentList, Relation, Subject, View, ViewKind
from fund.tui.workspace.layout import NAME_CHARS, TICKER_CHARS, clean_label

__all__ = ["ListStore"]

logger = logging.getLogger(__name__)

_Outcome = TypeVar("_Outcome")

_NAMESPACE = ("workspace", "lists")
# One store search returns at most `limit` rows (10 by default), so reads page.
_PAGE = 100


class ListStore:
    """The named instrument lists of one user.

    No method raises. A store that is down or a record that cannot be read answers with
    the documented failure value (``False``, ``None`` or an empty list) and a warning in
    the log, because the cockpit calls these while a screen is open.

    Names are cleaned of control characters and cut to
    :data:`~fund.tui.workspace.layout.NAME_CHARS` before they are used, so the name
    read back may differ from the one given. Text read from the store is cleaned the
    same way.

    Args:
        store: A LangGraph store (``put`` / ``get`` / ``search`` / ``delete``), shared
            with the rest of the app; ``InMemoryStore`` in tests, ``PostgresStore``
            live.
    """

    def __init__(self, store: Any) -> None:
        self._store = store

    def names(self) -> list[str]:
        """The names of the lists that can be read, sorted; empty on store failure."""
        return [kept.name for kept in self.load_all() or ()]

    def load_all(self) -> tuple[InstrumentList, ...] | None:
        """Every list that can be read, sorted by name.

        Returns:
            The lists; ``None`` when the store failed, which an empty tuple is not.
        """
        return self._attempt("list the lists", self._readable_lists, None)

    def holds(self, name: str) -> bool | None:
        """Say whether a record is kept under ``name``, readable or not.

        A list that cannot be read is in neither :meth:`names` nor :meth:`load`, yet
        :meth:`save` would replace it, so a new name is checked here.

        Returns:
            Whether the name is taken; ``None`` when the store failed.
        """
        return self._attempt(
            "look a list up",
            lambda: self._store.get(_NAMESPACE, _key(name)) is not None,
            None,
        )

    def load(self, name: str) -> InstrumentList | None:
        """The list kept under ``name``.

        Returns:
            The list, or ``None`` when there is none by that name, its record cannot
            be read or the store failed.
        """
        return self._attempt("load a list", lambda: self._load(_key(name)), None)

    def save(self, instrument_list: InstrumentList) -> bool:
        """Keep ``instrument_list``, replacing a list of the same name.

        Returns:
            ``True`` when it was saved. ``False`` when the store failed, or when the
            name, a ticker or a view's subject is empty once cleaned.
        """
        key = _key(instrument_list.name)
        if not key:
            return False
        return self._attempt(
            "save a list", lambda: self._put(key, instrument_list), False
        )

    def rename(self, old: str, new: str) -> bool:
        """Move the list kept under ``old``, with its views, to ``new``.

        Returns:
            ``True`` when the list is now kept under ``new``. ``False``, with nothing
            replaced, when ``new`` is empty once cleaned or already taken, when
            ``old`` has no readable list or when the store failed; a failure part-way
            can leave the list under both names.
        """
        source, target = _key(old), _key(new)
        if not target:
            return False
        return self._attempt("rename a list", lambda: self._move(source, target), False)

    def delete(self, name: str) -> bool:
        """Forget the list kept under ``name``.

        Returns:
            ``True`` when the store accepted the delete, also for a name that was not
            kept; ``False`` when the store failed.
        """
        return self._attempt("delete a list", lambda: self._remove(_key(name)), False)

    def _attempt(
        self, action: str, call: Callable[[], _Outcome], failure: _Outcome
    ) -> _Outcome:
        try:
            return call()
        except Exception as error:
            # Only the error is logged: a list name is the user's own text.
            logger.warning(
                "instrument list store: could not %s (%s: %s)",
                action,
                type(error).__name__,
                error,
            )
            return failure

    def _put(self, key: str, instrument_list: InstrumentList) -> bool:
        record = _record_of(instrument_list)
        # A record that cannot be read back is never listed, so it is refused here
        # rather than accepted and lost.
        _list_from_record(key, record)
        # A store configured for semantic search would otherwise send every list to
        # an embedding model; a list is only ever read back by key.
        self._store.put(_NAMESPACE, key, record, index=False)
        return True

    def _move(self, source: str, target: str) -> bool:
        kept = self._load(source)
        if kept is None:
            return False
        if source == target:
            return True
        # The raw item, so a list that cannot be read is not overwritten either.
        if self._store.get(_NAMESPACE, target) is not None:
            return False
        self._put(target, kept)
        # The old key goes last, so a failure in between leaves two copies, not none.
        return self._remove(source)

    def _remove(self, key: str) -> bool:
        self._store.delete(_NAMESPACE, key)
        return True

    def _load(self, key: str) -> InstrumentList | None:
        item = self._store.get(_NAMESPACE, key)
        return None if item is None else _readable(key, item.value)

    def _readable_lists(self) -> tuple[InstrumentList, ...]:
        records: dict[str, Any] = {}
        offset = 0
        while True:
            page = self._store.search(_NAMESPACE, limit=_PAGE, offset=offset)
            # Keyed, so a row shifted onto two pages by a concurrent writer counts once.
            records.update((item.key, item.value) for item in page)
            if len(page) < _PAGE:
                break
            offset += _PAGE
        found = (
            _readable(key, record)
            for key, record in sorted(records.items())
            # A key that cleaning would change can never be loaded by its name.
            if key == _key(key)
        )
        return tuple(kept for kept in found if kept is not None)


def _key(name: str) -> str:
    return clean_label(name, NAME_CHARS)


def _record_of(instrument_list: InstrumentList) -> dict[str, Any]:
    # The name is left out: the key holds it, so the two can never disagree.
    return {
        "tickers": list(instrument_list.tickers),
        "views": [asdict(view) for view in instrument_list.views],
    }


def _readable(key: str, record: Any) -> InstrumentList | None:
    try:
        return _list_from_record(key, record)
    except (KeyError, TypeError, ValueError) as error:
        logger.warning(
            "instrument list store: skipped an unreadable list (%s)",
            type(error).__name__,
        )
        return None


def _list_from_record(name: str, record: Any) -> InstrumentList:
    tickers = record["tickers"]
    # A string would otherwise be read as one ticker per character.
    if not isinstance(tickers, list | tuple):
        raise TypeError("stored tickers are not a list")
    return InstrumentList(
        name,
        tuple(_stored_text(ticker, TICKER_CHARS) for ticker in tickers),
        tuple(_view_from_record(view) for view in record["views"]),
    )


def _view_from_record(record: Any) -> View:
    other = record["other"]
    return View(
        ViewKind(record["kind"]),
        _subject_from_record(record["subject"]),
        Relation(record["relation"]),
        float(record["value"]),
        None if other is None else _subject_from_record(other),
        bool(record["times_current"]),
    )


def _subject_from_record(record: Any) -> Subject:
    return Subject(_stored_text(record["name"], NAME_CHARS), bool(record["is_sector"]))


def _stored_text(value: object, limit: int) -> str:
    text = clean_label(value, limit)
    if not text:
        raise ValueError("a stored name is empty or not text")
    return text
