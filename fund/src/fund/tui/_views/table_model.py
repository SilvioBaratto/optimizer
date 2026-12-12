"""The state of the TABLE function's grid screen, with no widget and no database.

:class:`GridState` holds what the user has asked of one table (the columns, the order,
the filters and which page they are on) and builds the :class:`PageRequest` that reads
it. The view only draws it. Keeping the rules here, in plain Python, lets them be tested
without a terminal and lets the filter, chart and export steps build on the same state.

This imports only the standard library and ``portopt_db.table_browser``, itself standard
library only.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass

from portopt_db.table_browser import (
    ColumnFilter,
    ColumnInfo,
    ColumnKind,
    FilterOp,
    PageRequest,
    SortDirection,
    TableDetail,
    TablePage,
    operators_for,
)

__all__ = ["FilterOffer", "GridState"]

# These kinds have no order a user could read, whatever an index says.
_UNORDERED_KINDS = frozenset({ColumnKind.JSON, ColumnKind.BINARY, ColumnKind.OTHER})
_KEY_ORDER: tuple[str | None, SortDirection] = (None, SortDirection.ASC)
_ARROWS = {SortDirection.ASC: "↑", SortDirection.DESC: "↓"}
# The stack holds only the first page's ``None`` while the user is on page 1.
_ONE_CURSOR = 1
_KEY_ORDER_LABEL = "key order"


def _default_order(
    detail: TableDetail, columns: dict[str, ColumnInfo]
) -> tuple[str | None, SortDirection]:
    """Newest first on the date column, which a plain primary-key order cannot say.

    The date column only leads when the reader will serve it: an unindexed one would
    scan a large table, and a nullable one is refused as not sortable.
    """
    date = columns.get(detail.date_column or "")
    if date is not None and date.indexed and not date.nullable:
        return date.name, SortDirection.DESC
    return _KEY_ORDER


@dataclass(frozen=True)
class FilterOffer:
    """What one column may be filtered with, and why it may not.

    Attributes:
        ops: The operators the column is offered, in the order a dialog lists them;
            empty when the column is not offered.
        reason: A sentence a user can read that says why the column is not offered,
            ``None`` when it is.
    """

    ops: tuple[FilterOp, ...]
    reason: str | None = None


def _unfilterable_reason(column: ColumnInfo, *, large: bool) -> str | None:
    """The sentence that says why ``column`` cannot be filtered, or ``None``."""
    if column.hidden:
        return f"{column.name}'s values are hidden, so it cannot be filtered."
    if not operators_for(column.kind, large=large):
        return (
            f"{column.name} is a {column.type_name} column, which cannot be filtered."
        )
    if large and not column.indexed:
        return (
            f"{column.name} does not lead an index, so filtering on it would scan "
            "the whole table."
        )
    return None


def _unsortable_reason(column: ColumnInfo, *, large: bool) -> str | None:
    """The sentence that says why ``column`` cannot be sorted, or ``None``."""
    if column.hidden:
        return (
            f"{column.name}'s values are hidden, so the table cannot be sorted by it."
        )
    if column.kind in _UNORDERED_KINDS:
        return f"{column.name} is a {column.type_name} column, which cannot be sorted."
    # Keyset paging over NULLs is ambiguous, so the reader refuses them too.
    if column.nullable:
        return f"{column.name} can be empty, so the table cannot be sorted by it."
    if large and not column.indexed:
        return (
            f"{column.name} has no index and the table is too large to sort "
            "without one."
        )
    return None


class GridState:
    """What the grid screen shows of one table, and the page request it implies.

    A new state shows the table's non-hidden columns, in the default order, on the first
    page. Assigning ``chosen``, ``show_hidden`` or ``filters``, changing the order and
    falling back to key order all return to the first page, because a cursor only fits
    the order, filters and columns it was made under.

    Attributes:
        detail: The table the state is about.
        sort: The column the page is ordered by, or ``None`` for the primary key.
        direction: The order of ``sort``.
        is_default_order: Whether the order is the one the table opens in, which the
            header click cycle returns to.
        cursors: A stack of cursors, one per page walked; index 0 is ``None`` for the
            first page and the last item is the cursor of the page on screen.
    """

    def __init__(self, detail: TableDetail) -> None:
        """Start on the first page of ``detail``, in its default order.

        Args:
            detail: The table's description, as the reader returned it.
        """
        self.detail = detail
        self._columns = {column.name: column for column in detail.columns}
        self._chosen = tuple(c.name for c in detail.columns if not c.hidden)
        self._show_hidden = False
        self._filters: tuple[ColumnFilter, ...] = ()
        self._default = _default_order(detail, self._columns)
        self.sort, self.direction = self._default
        self.is_default_order = True
        self.cursors: list[tuple[object, ...] | None] = [None]

    @property
    def chosen(self) -> tuple[str, ...]:
        """The columns the user asked to see, hidden-by-default ones excepted."""
        return self._chosen

    @chosen.setter
    def chosen(self, names: Sequence[str]) -> None:
        self._chosen = tuple(names)
        self.reset_paging()

    @property
    def show_hidden(self) -> bool:
        """Whether the hidden-by-default columns are read and shown."""
        return self._show_hidden

    @show_hidden.setter
    def show_hidden(self, shown: bool) -> None:
        self._show_hidden = shown
        self.reset_paging()

    @property
    def filters(self) -> tuple[ColumnFilter, ...]:
        """The conditions every row on the page must meet."""
        return self._filters

    @filters.setter
    def filters(self, conditions: Sequence[ColumnFilter]) -> None:
        self._filters = tuple(conditions)
        self.reset_paging()

    @property
    def page_number(self) -> int:
        """The number of the page on screen, counted from 1."""
        return len(self.cursors)

    @property
    def on_first_page(self) -> bool:
        """Whether the page on screen is the first one."""
        return len(self.cursors) == _ONE_CURSOR

    def copy(self) -> GridState:
        """Return a state that can change without touching this one.

        The view tries a change on a copy and keeps it only when the page is read.
        """
        twin = copy.copy(self)
        twin.cursors = list(self.cursors)
        return twin

    def column(self, name: str) -> ColumnInfo:
        """Return one of the table's columns.

        Args:
            name: A column name of the table.

        Returns:
            The column's description.

        Raises:
            KeyError: If the table has no such column.
        """
        return self._columns[name]

    def visible_columns(self) -> tuple[str, ...]:
        """List the columns a page request selects, in table order.

        A hidden-by-default column is selected only while ``show_hidden`` is on, so its
        value is not read otherwise, whatever ``chosen`` holds.
        """
        wanted = set(self._chosen)
        return tuple(
            column.name
            for column in self.detail.columns
            if (self._show_hidden if column.hidden else column.name in wanted)
        )

    def choosable_columns(self) -> tuple[str, ...]:
        """List the columns a user may pick to show or to filter on, in table order.

        A column hidden by default is left out: ``show_hidden`` governs it, not the
        choice of columns.
        """
        return tuple(column.name for column in self.detail.columns if not column.hidden)

    def display_columns(self) -> tuple[str, ...]:
        """List the columns of the grid's header, in table order.

        Every chosen column and every hidden-by-default one, so a masked column still
        has its place in the header while its cells read ``(hidden)``.
        """
        wanted = set(self._chosen)
        return tuple(
            column.name
            for column in self.detail.columns
            if column.hidden or column.name in wanted
        )

    def is_masked(self, name: str) -> bool:
        """Whether the column is hidden by default and not shown right now."""
        return self._columns[name].hidden and not self._show_hidden

    def request(self) -> PageRequest:
        """Build the request for the page on screen.

        Returns:
            The request for the selected columns, filters and order, from the cursor
            at the top of the stack.
        """
        return PageRequest(
            table=self.detail.info.ref,
            columns=self.visible_columns(),
            filters=self._filters,
            sort=self.sort,
            direction=self.direction,
            after=self.cursors[-1],
        )

    def advance(self, page: TablePage) -> None:
        """Move to the page after ``page``.

        Args:
            page: The page on screen. A page with no ``next_cursor`` was the last one,
                so nothing is pushed.
        """
        if page.next_cursor is not None:
            self.cursors.append(page.next_cursor)

    def back(self) -> bool:
        """Move to the page before this one.

        Returns:
            ``True`` when the state moved back, ``False`` on the first page.
        """
        if self.on_first_page:
            return False
        self.cursors.pop()
        return True

    def reset_paging(self) -> None:
        """Return to the first page."""
        self.cursors = [None]

    def filter_offer(self, column: str) -> FilterOffer:
        """Say what ``column`` may be filtered with.

        A column is offered the operators of its kind when the table is small, and on a
        large table only when it leads an index, because any other filter would scan
        the table. A column hidden by default is never offered, nor is one whose kind
        has no comparison (JSON, binary, unrecognised types).

        Args:
            column: The column the user wants to filter on.

        Returns:
            The operators, or no operators and a sentence the user can read.
        """
        info = self._columns.get(column)
        if info is None:
            return FilterOffer((), f"{column} is not a column of this table.")
        large = self.detail.info.is_large
        reason = _unfilterable_reason(info, large=large)
        if reason is not None:
            return FilterOffer((), reason)
        return FilterOffer(operators_for(info.kind, large=large))

    def add_filter(self, condition: ColumnFilter) -> None:
        """Add a condition after the others and return to the first page.

        Args:
            condition: The filter to add. Whether the table can answer it is for the
                reader to say; see :meth:`filter_offer` for what a dialog offers.
        """
        self.filters = (*self._filters, condition)

    def remove_filter(self, index: int) -> None:
        """Remove the condition at ``index`` and return to the first page.

        Args:
            index: The condition's place in :attr:`filters`, counted from 0.

        Raises:
            IndexError: If there is no filter at ``index``.
        """
        if not 0 <= index < len(self._filters):
            raise IndexError(f"there is no filter {index}")
        self.filters = (*self._filters[:index], *self._filters[index + 1 :])

    def replace_filter(self, condition: ColumnFilter) -> None:
        """Add a condition, dropping any other on the same column and operator.

        Args:
            condition: The filter to put in place of its counterpart.
        """
        kept = (
            other
            for other in self._filters
            if (other.column, other.op) != (condition.column, condition.op)
        )
        self.filters = (*kept, condition)

    def can_sort(self, column: str) -> tuple[bool, str]:
        """Say whether the table can be ordered by ``column``.

        Args:
            column: The column the user wants to sort by.

        Returns:
            ``(True, "")``, or ``(False, reason)`` where the reason is a sentence the
            user can read: the column has no order, can be empty, or has no index on a
            table too large to sort without one.
        """
        info = self._columns.get(column)
        if info is None:
            return False, f"{column} is not a column of this table."
        reason = _unsortable_reason(info, large=self.detail.info.is_large)
        return (True, "") if reason is None else (False, reason)

    def toggle_sort(self, column: str) -> None:
        """Take the next step of ``column``'s cycle and return to the first page.

        A column goes ascending, then descending, then back to the default order. On
        the default date column the descending step already is the default, so it
        alternates between the two.

        Args:
            column: A column the table can be sorted by; see :meth:`can_sort`.
        """
        if self.sort != column:
            self._order(column, SortDirection.ASC)
        elif self.direction is SortDirection.ASC:
            self._order(column, SortDirection.DESC)
        elif self.is_default_order:
            self._order(column, SortDirection.ASC)
        else:
            self._order(*self._default)
        self.reset_paging()

    def fall_back_to_key_order(self) -> None:
        """Make the primary-key order the default, for a table that refused the date."""
        self._default = _KEY_ORDER
        self._order(*_KEY_ORDER)
        self.reset_paging()

    def order_label(self) -> str:
        """Describe the order for the header line."""
        if self.sort is None:
            return _KEY_ORDER_LABEL
        return f"sorted by {self.sort} {_ARROWS[self.direction]}"

    def header_label(self, name: str) -> str:
        """Return the text of a column's header: its name, plus an arrow if it sorts.

        Args:
            name: A column of the table.
        """
        if self.sort != name:
            return name
        return f"{name} {_ARROWS[self.direction]}"

    def _order(self, sort: str | None, direction: SortDirection) -> None:
        self.sort = sort
        self.direction = direction
        self.is_default_order = (sort, direction) == self._default
