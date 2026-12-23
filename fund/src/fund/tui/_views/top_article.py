"""The article of the TOP screen: the chosen headline's text, read on a worker.

``TopArticle`` is the pane under the headlines. It draws the title, meta line and link
of the headline chosen last at once and reads the text for it; an answer that comes
back after another headline was chosen, or after the pane was cleared, is dropped, and
a failed read says so in one sentence with no cause in it.

At module scope this imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from fund import observe
from fund.tui._views.detail_worker import start_detail_read
from fund.tui._views.instrument_detail import (
    DetailChannel,
    DetailIdentity,
    DetailStatus,
    detail_note,
    make_detail_read,
)
from fund.tui._views.news_article_pane import ArticlePane
from fund.tui._views.shell import _short_session
from fund.tui._views.stored_text import layout_width
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.top_model import build_article, pending_article

if TYPE_CHECKING:
    import uuid
    from collections.abc import Hashable

    from portopt_db.macro_views import MacroHeadline
    from sqlalchemy.orm import Session

    from fund.tui._views.instrument_detail import DetailAnswer
    from fund.tui._views.news_model import ArticleText
    from fund.tui._views.shell import ShellView

__all__ = ["TopArticle"]

_GROUP = "macro-article"
_NOTHING_CHOSEN = "press enter or click a headline to read the article"
_WHAT = "the article"


def _read_body(session: Session, _label: str, news_id: Hashable) -> str | None:
    return observe.macro_article_body(session, cast("uuid.UUID", news_id))


class TopArticle(ArticlePane):
    """The pane of one macro article, or the sentence that none is chosen."""

    def __init__(self, host: ShellView, **kwargs: Any) -> None:
        """Build an empty pane.

        Args:
            host: The view whose session the reads use.
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self._host = host
        self._chosen: MacroHeadline | None = None
        self._body: tuple[DetailIdentity, str | None] | None = None
        self._channel = DetailChannel(host.view_key, FailureLog("read", "screen"))

    def on_mount(self) -> None:
        """Say that nothing is chosen yet."""
        self.redraw()

    def choose(self, headline: MacroHeadline) -> None:
        """Show one headline and read its text; the one already shown is left as is.

        Args:
            headline: The headline that was chosen.
        """
        if headline == self._chosen:
            return
        self._chosen = headline
        self.scroll_home(animate=False)
        identity = self._identity()
        if identity is not None and self._channel.wants(identity):
            request = self._channel.begin(identity)
            scope = partial(_short_session, self._host.shell._session_factory)
            read = make_detail_read(request, identity, scope, _read_body)
            start_detail_read(self, _GROUP, read, self._apply)
        self.redraw()

    def clear(self) -> None:
        """Forget the chosen headline and drop any read still out."""
        self._chosen = self._body = None
        self._channel.reset()
        self.scroll_home(animate=False)
        self.redraw()

    def redraw(self) -> None:
        """Lay the text out again for the view's current width."""
        headline = self._chosen
        if headline is None:
            self.show_sentence(_NOTHING_CHOSEN)
            return
        self.show(self._text(headline, layout_width(self._host.size.width)))

    def _text(self, headline: MacroHeadline, width: int) -> ArticleText:
        identity = self._identity()
        if self._body is not None and self._body[0] == identity:
            return build_article(headline, self._body[1], width)
        pending = pending_article(headline, width)
        if self._channel.failed != identity:
            return pending
        return dataclasses.replace(pending, body=detail_note(_WHAT))

    def _identity(self) -> DetailIdentity | None:
        if self._chosen is None:
            return None
        news_id = self._chosen.news_id
        # The first field is what the failure log names.
        return DetailIdentity(str(news_id), "body", news_id)

    def _apply(self, answer: DetailAnswer) -> None:
        outcome = self._channel.accept(
            answer.request, answer.identity, answer.outcome, self._identity()
        )
        if outcome.status is DetailStatus.STALE:
            return
        if outcome.status is DetailStatus.PAINT:
            self._body = (answer.identity, outcome.value)
        self.redraw()
