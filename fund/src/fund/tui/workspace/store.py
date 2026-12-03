"""Workspace layouts, kept in the LangGraph store.

The cockpit reopens the way it was left, and a user can keep a few named layouts to
switch between. A layout is a user-interface preference, not fund data, so it follows
the Ask history (:mod:`fund.tui.ask_history`): it lives in the LangGraph store, is
written off the event loop and passes through no ``fund.actions`` path or audit row.

Agent-stack-free on purpose, like the rest of ``fund.tui``: the store is any object
with the LangGraph ``put`` / ``get`` / ``search`` / ``delete`` methods, so importing
this module pulls no ``langgraph``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any, TypeVar

from fund.tui.workspace.layout import (
    NAME_CHARS,
    LayoutSpec,
    clean_label,
    layout_from_record,
    layout_to_record,
)

__all__ = ["MAX_NAMED_LAYOUTS", "LayoutStore"]

logger = logging.getLogger(__name__)

_Outcome = TypeVar("_Outcome")

# Bounds what the layout picker has to list and what a runaway save loop can store.
MAX_NAMED_LAYOUTS = 20
_NAMESPACE = ("workspace", "layout")
_LAST_KEY = "last"
_NAMED_PREFIX = "named:"
# One store search returns at most `limit` rows (10 by default), so reads page.
_PAGE = 100


class LayoutStore:
    """The workspace layouts of one user: the one last shown and the named ones.

    No method raises. A store that is down or a record that cannot be read answers with
    the documented failure value (``False``, ``None`` or an empty list) and a warning in
    the log, because the shell calls these while it starts and while the user types.

    Args:
        store: A LangGraph store (``put`` / ``get`` / ``search`` / ``delete``), shared
            with the rest of the app; ``InMemoryStore`` in tests, ``PostgresStore``
            live.
        known_keys: Function keys the workspace can open. A stored layout that names
            any other function has that panel replaced on load.
    """

    def __init__(self, store: Any, known_keys: frozenset[str]) -> None:
        self._store = store
        self._known_keys = known_keys

    def save_last(self, layout: LayoutSpec) -> bool:
        """Remember ``layout`` as the one to reopen with.

        Returns:
            ``True`` when it was saved, ``False`` when the store failed.
        """
        return self._attempt(
            "save the last layout", lambda: self._put(_LAST_KEY, layout), False
        )

    def load_last(self) -> LayoutSpec | None:
        """The layout the cockpit was last left with.

        Returns:
            The layout, repaired where its record was damaged or out of date, or
            ``None`` when none is saved, the record is unusable or the store failed.
        """
        return self._attempt(
            "load the last layout", lambda: self._load(_LAST_KEY), None
        )

    def save_named(self, layout: LayoutSpec) -> bool:
        """Keep ``layout`` under its name, replacing a layout of the same name.

        The name is cleaned of control characters and cut to
        :data:`~fund.tui.workspace.layout.NAME_CHARS` before it is used, so the name
        read back may differ from the one given.

        Returns:
            ``True`` when it was saved. ``False`` when the store failed, when the name
            is empty once cleaned, or when :data:`MAX_NAMED_LAYOUTS` other layouts
            are already kept.
        """
        name = clean_label(layout.name, NAME_CHARS)
        if not name:
            return False
        return self._attempt(
            "save a named layout", lambda: self._put_named(name, layout), False
        )

    def load_named(self, name: str) -> LayoutSpec | None:
        """The layout kept under ``name``.

        Returns:
            The layout, repaired where its record was damaged or out of date, or
            ``None`` when there is none by that name, the record is unusable or the
            store failed.
        """
        key = _NAMED_PREFIX + clean_label(name, NAME_CHARS)
        return self._attempt("load a named layout", lambda: self._load(key), None)

    def names(self) -> list[str]:
        """The names of the kept layouts, sorted; empty when the store failed."""
        return self._attempt("list the named layouts", self._named_names, [])

    def delete_named(self, name: str) -> bool:
        """Forget the layout kept under ``name``.

        Returns:
            ``True`` when the store accepted the delete, also for a name that was not
            kept; ``False`` when the store failed.
        """
        key = _NAMED_PREFIX + clean_label(name, NAME_CHARS)
        return self._attempt("delete a named layout", lambda: self._remove(key), False)

    def _attempt(
        self, action: str, call: Callable[[], _Outcome], failure: _Outcome
    ) -> _Outcome:
        try:
            return call()
        except Exception as error:
            # Only the error is logged: a layout name is the user's own text.
            logger.warning(
                "workspace layout store: could not %s (%s: %s)",
                action,
                type(error).__name__,
                error,
            )
            return failure

    def _put(self, key: str, layout: LayoutSpec) -> bool:
        clean = replace(layout, name=clean_label(layout.name, NAME_CHARS))
        # A store configured for semantic search would otherwise send every layout to
        # an embedding model; a layout is only ever read back by key.
        self._store.put(_NAMESPACE, key, layout_to_record(clean), index=False)
        return True

    def _put_named(self, name: str, layout: LayoutSpec) -> bool:
        kept = self._named_names()
        if name not in kept and len(kept) >= MAX_NAMED_LAYOUTS:
            return False
        return self._put(_NAMED_PREFIX + name, layout)

    def _remove(self, key: str) -> bool:
        self._store.delete(_NAMESPACE, key)
        return True

    def _load(self, key: str) -> LayoutSpec | None:
        item = self._store.get(_NAMESPACE, key)
        if item is None:
            return None
        return layout_from_record(item.value, self._known_keys)

    def _named_names(self) -> list[str]:
        keys: set[str] = set()
        offset = 0
        while True:
            page = self._store.search(_NAMESPACE, limit=_PAGE, offset=offset)
            # A set, so a row shifted onto two pages by a concurrent writer counts once.
            keys.update(item.key for item in page)
            if len(page) < _PAGE:
                break
            offset += _PAGE
        labels = (
            clean_label(key.removeprefix(_NAMED_PREFIX), NAME_CHARS)
            for key in keys
            if key.startswith(_NAMED_PREFIX)
        )
        return sorted({label for label in labels if label})
