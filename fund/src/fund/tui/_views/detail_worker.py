"""Running a second read of a screen from one of its panes.

A pane under a list, such as a sector's companies or an article's text, reads what was
chosen without holding up the list's own read. :func:`start_detail_read` runs the read
``instrument_detail.make_detail_read`` built on a thread of the pane and hands the
answer back on the event loop.

This module imports only the standard library.
"""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual.widget import Widget

    from fund.tui._views.instrument_detail import DetailAnswer

__all__ = ["start_detail_read"]


def start_detail_read(
    owner: Widget,
    group: str,
    read: Callable[[], DetailAnswer],
    apply: Callable[[DetailAnswer], None],
) -> None:
    """Run a detail read on a worker thread and deliver its answer to the loop.

    Args:
        owner: The mounted widget whose worker this is.
        group: The worker group. A new read cancels the earlier worker, but a thread
            cannot be stopped and still calls ``apply``, so ``apply`` must drop a late
            answer, as ``DetailChannel.accept`` does.
        read: The read, which returns an answer and never raises.
        apply: Called on the event loop with the answer.
    """

    def fetch() -> None:
        answer = read()
        # The loop is gone once the app has exited while a read was still running.
        with suppress(RuntimeError):
            owner.app.call_from_thread(apply, answer)

    owner.run_worker(fetch, thread=True, group=group, exclusive=True)
