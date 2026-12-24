"""How the TABLE function describes and logs a failed read.

A database error's text ends with the statement and its bound parameters, which are a
page's cursor and whatever a user typed into a filter, so a failure is logged by its
class and cause only. :class:`FailureLog` also keeps one persistent fault from filling
the log: pressing ``Reload`` against a database that is down logs the first failure of
a table, not every press.

At module scope this imports the stdlib, the standard-library-only ``portopt_db`` port,
``fund.text_safety`` and the shell's logger, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from portopt_db.table_browser import TableRef

from fund.text_safety import strip_control
from fund.tui._views.shell import _error_text, logger

__all__ = ["FailureLog", "failure_cause"]


def failure_cause(exc: BaseException) -> str:
    """Describe a failed read for the log: its class and cause, never a bound value.

    A database error's text ends with the statement and its bound parameters, which
    are the cursor of the page and the text a user typed into a filter. Of those only
    the driver's class and the SQLSTATE are kept; a failure with no SQLSTATE never
    reached a statement (a lost connection), so the driver's first line is safe to add.

    Args:
        exc: What the read raised.

    Returns:
        One line, ``Type: cause``.
    """
    driver = getattr(exc, "orig", None)
    if driver is None:
        return _error_text(exc)
    state = getattr(driver, "pgcode", None)
    if state:
        return f"{type(exc).__name__}: {type(driver).__name__} (sqlstate {state})"
    return f"{type(exc).__name__}: {_error_text(driver)}"


def _traceback_source(exc: BaseException) -> BaseException | None:
    # The last line of a database error's traceback is its full text, bound values
    # included, so only other failures (a bug in the reader, say) keep theirs.
    return None if getattr(exc, "orig", None) is not None else exc


class FailureLog:
    """Logs a failed read once for each distinct cause.

    The same cause on the same table is logged once, however many times the read is
    tried again, until the read succeeds or the grid is cleared. Another table failing
    with the same cause is a new fault and is logged too. The instrument screens use it
    for their own reads, naming the screen and the symbol where a table is named here.
    """

    def __init__(self, action: str = "read", subject: str = "table") -> None:
        """Start with nothing logged.

        Args:
            action: What was being done when it failed, as the log line says it
                (``read``, ``export``); each kind of work keeps a log of its own, so a
                failed export is not hidden by the failed read before it.
            subject: What kind of thing the failures are about, as the log line says it
                (``table``, ``instrument``).
        """
        self._action = action
        self._subject = subject
        self._last: tuple[str, str] | None = None

    def record(self, ref: TableRef | str, exc: BaseException) -> None:
        """Log a failure of ``ref`` unless that same fault was the last one logged.

        Args:
            ref: The table whose read failed, or for another subject the name the log
                line gives it.
            exc: What the read raised.
        """
        name = strip_control(ref if isinstance(ref, str) else ref.qualified)
        cause = failure_cause(exc)
        if self._last != (name, cause):
            logger.warning(
                "%s %s %s failed: %s",
                self._subject,
                name,
                self._action,
                cause,
                exc_info=_traceback_source(exc),
            )
        self._last = (name, cause)

    def clear(self) -> None:
        """Forget the last fault, so the next failure is logged afresh."""
        self._last = None
