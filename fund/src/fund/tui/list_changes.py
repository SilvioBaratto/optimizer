"""The changes the user makes to the saved lists, on the thread that writes them.

Each change goes through a :class:`~fund.tui.list_store.ListStore` and answers with why
it was not made, or ``None``. :func:`apply_change` then reads the lists again, so the
screens show what the store now holds rather than what was asked for. Nothing here
touches a widget or the event loop, and nothing raises for a store that fails.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal, NamedTuple

from fund.lab_types import MAX_LIST_NAMES, InstrumentList, ListFull, View
from fund.tui._views.lab_model import SavedLists
from fund.tui.list_store import ListStore

__all__ = [
    "VIEW_ALREADY_THERE",
    "Change",
    "ChangeOutcome",
    "Refusal",
    "add",
    "add_view",
    "apply_change",
    "create",
    "delete",
    "full_list",
    "read_lists",
    "remove",
    "remove_view",
    "rename",
]


class Refusal(NamedTuple):
    """Why a change was not made, in words for the user.

    Attributes:
        sentence: Plain text, never markup; it carries no detail of a failure.
        severity: ``"information"`` when nothing is wrong, such as a name already on
            the list.
    """

    sentence: str
    severity: Literal["information", "warning"] = "warning"


Change = Callable[[ListStore], Refusal | None]

_NOT_SAVED = Refusal("The change was not saved.")
VIEW_ALREADY_THERE = Refusal("That view is already there.", "information")


class ChangeOutcome(NamedTuple):
    """What one change brought back.

    Attributes:
        refusal: Why it was not made, or ``None`` when it was.
        saved: The lists as read after it.
    """

    refusal: Refusal | None
    saved: SavedLists


def create(lists: ListStore, name: str) -> Refusal | None:
    """Keep a new, empty list.

    Args:
        lists: Where the lists are kept.
        name: A cleaned name; one already taken is not written over.

    Returns:
        ``None`` when the list was saved, else why not.
    """
    refused = _name_refusal(lists, name)
    if refused is not None:
        return refused
    return _saved(lists.save(InstrumentList(name, ())))


def rename(lists: ListStore, old: str, new: str) -> Refusal | None:
    """Move a list, with its views, to another name.

    Args:
        lists: Where the lists are kept.
        old: The list to move.
        new: A cleaned name; the same as ``old`` changes nothing, and one already
            taken is not written over.

    Returns:
        ``None`` when the list is kept under ``new``, else why not.
    """
    if new == old:
        return None
    refused = _name_refusal(lists, new)
    if refused is not None:
        return refused
    return _saved(lists.rename(old, new))


def delete(lists: ListStore, name: str) -> Refusal | None:
    """Forget a list and its views.

    Args:
        lists: Where the lists are kept.
        name: The list to forget.

    Returns:
        ``None`` when the store accepted the delete, else why not.
    """
    return _saved(lists.delete(name))


def add(lists: ListStore, name: str, ticker: str) -> Refusal | None:
    """Put an instrument at the end of a list.

    Args:
        lists: Where the lists are kept.
        name: The list to add to.
        ticker: The Yahoo symbol of the instrument.

    Returns:
        ``None`` when it was added and saved, else why not: the list is full or gone,
        already holds it, or cannot be written.
    """
    kept = lists.load(name)
    if kept is None:
        return _gone(name)
    try:
        grown = kept.adding(ticker)
    except ListFull:
        return full_list(name)
    if grown is kept:
        return Refusal(f'{ticker} is already on "{name}".', "information")
    return _saved(lists.save(grown))


def remove(lists: ListStore, name: str, ticker: str) -> Refusal | None:
    """Take an instrument off a list; the views that name it are kept.

    Args:
        lists: Where the lists are kept.
        name: The list to remove from.
        ticker: The instrument to take off.

    Returns:
        ``None`` when the list was saved without it, else why not.
    """
    kept = lists.load(name)
    if kept is None:
        return _gone(name)
    return _saved(lists.save(kept.removing(ticker)))


def add_view(lists: ListStore, name: str, view: View) -> Refusal | None:
    """Keep one more view with a list, after those it has.

    Args:
        lists: Where the lists are kept.
        name: The list the view is typed on.
        view: The view.

    Returns:
        ``None`` when it was added and saved, else why not: the list is gone, already
        has the same view, or cannot be written.
    """
    kept = lists.load(name)
    if kept is None:
        return _gone(name)
    if view in kept.views:
        return VIEW_ALREADY_THERE
    return _saved(lists.save(replace(kept, views=(*kept.views, view))))


def remove_view(lists: ListStore, name: str, view: View) -> Refusal | None:
    """Take a view off a list, found by what it says.

    Args:
        lists: Where the lists are kept.
        name: The list the view is kept with.
        view: The view to take off; one the list does not keep changes nothing.

    Returns:
        ``None`` when the list was saved without it, else why not.
    """
    kept = lists.load(name)
    if kept is None:
        return _gone(name)
    others = tuple(each for each in kept.views if each != view)
    return _saved(lists.save(replace(kept, views=others)))


def full_list(name: str) -> Refusal:
    """Say that a list takes no further name.

    Args:
        name: The full list.

    Returns:
        The refusal.
    """
    return Refusal(f'"{name}" is full: a list holds at most {MAX_LIST_NAMES} names.')


def read_lists(store: Any) -> SavedLists:
    """Read every list; no store and a failed read both mean nothing is kept.

    Args:
        store: The LangGraph store, or ``None``.

    Returns:
        The lists, marked unreadable when there is nothing to read them from.
    """
    lists = None if store is None else ListStore(store).load_all()
    if lists is None:
        return SavedLists(readable=False)
    return SavedLists(lists)


def apply_change(store: Any, change: Change) -> ChangeOutcome:
    """Make one change and read the lists as they are after it.

    Args:
        store: The LangGraph store, or ``None``, which saves nothing.
        change: One of the functions above with its names bound.

    Returns:
        The outcome.
    """
    refusal = _NOT_SAVED if store is None else change(ListStore(store))
    return ChangeOutcome(refusal, read_lists(store))


def _name_refusal(lists: ListStore, name: str) -> Refusal | None:
    """Say why ``name`` cannot be given to a list.

    The store is asked for the record itself: a list that cannot be read is not among
    the names, and saving under its name would write over it.
    """
    held = lists.holds(name)
    if held is None:
        return _NOT_SAVED
    if held:
        return Refusal(f'Not saved: a list named "{name}" already exists.')
    return None


def _gone(name: str) -> Refusal:
    return Refusal(f'The change was not saved: "{name}" cannot be read from the store.')


def _saved(done: bool) -> Refusal | None:
    return None if done else _NOT_SAVED
