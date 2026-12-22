"""The article pane of the N screen: the text of one article and its "also in" chips.

:class:`ArticlePane` draws what :mod:`fund.tui._views.news_model` made of one headline:
title, meta line, body and link as plain text, then the chips of the other instruments
that carried the same article. :class:`SiblingChips` is the chip line; a click on a chip
posts :class:`SiblingChips.Chosen`, which the workspace answers by linking its ticker to
that instrument. The pane reads nothing and holds no state beyond the symbols of the
chips it drew.

Every line is drawn with markup interpretation off, so a stored article can never style
the screen. At most :data:`~fund.tui._views.news_model.SIBLING_CHIPS` chips are drawn
and the rest is a count, so an article that 160 instruments carry never makes 160
widgets.

At module scope this imports Textual, Rich, the stdlib and the screen's pure modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rich.style import Style
from rich.text import Text
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import Static

from fund.tui._views.anr_actions import one_line
from fund.tui._views.table_widgets import set_line

if TYPE_CHECKING:
    from textual.app import ComposeResult

    from fund.tui._views.news_model import ArticleText

__all__ = ["ArticlePane", "SiblingChips"]

_TITLE_ID = "n-article-title"
_META_ID = "n-article-meta"
_BODY_ID = "n-article-body"
_LINK_ID = "n-article-link"
_CHIPS_ID = "n-article-chips"
_SYMBOL_CHARS = 16
_CHIP_GAP = "  "
_CHIP_ACTION = "open_sibling"
_CHIP_STYLE = Style(underline=True, bold=True)


class SiblingChips(Static):
    """The line of instruments that carried the same article, each a click target.

    Chips are spans of one text, so the line wraps with the panel and costs one widget
    however many instruments there are.
    """

    class Chosen(Message):
        """The user clicked the chip of an instrument.

        Attributes:
            symbol: The Yahoo symbol of the instrument, exactly as stored.
        """

        def __init__(self, symbol: str) -> None:
            super().__init__()
            self.symbol = symbol

    def __init__(self, **kwargs: Any) -> None:
        """Build an empty line.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__("", markup=False, **kwargs)
        self._symbols: tuple[str, ...] = ()

    def show(self, text: ArticleText | None) -> None:
        """Draw the caption and the chips of an article, or nothing.

        Args:
            text: The article's text; ``None`` or an article no other instrument carried
                hides the line.
        """
        if text is None or not text.chips:
            self._symbols = ()
            self.update("")
            self.display = False
            return
        self._symbols = tuple(chip.symbol for chip in text.chips)
        line = Text(f"{text.caption}:\n")
        for position, symbol in enumerate(self._symbols):
            # The click names the chip by its place, never by the stored symbol, so a
            # hostile symbol cannot become part of an action string.
            style = _CHIP_STYLE + Style(meta={"@click": f"{_CHIP_ACTION}({position})"})
            line.append(one_line(symbol, _SYMBOL_CHARS), style=style)
            line.append(_CHIP_GAP)
        if text.more_label:
            line.append(text.more_label)
        self.update(line)
        self.display = True

    def action_open_sibling(self, position: int) -> None:
        """Tell the workspace which chip was clicked.

        Args:
            position: The zero-based chip. One that is not on the line is ignored.
        """
        if 0 <= position < len(self._symbols):
            self.post_message(self.Chosen(self._symbols[position]))


class ArticlePane(VerticalScroll):
    """The scrolling text of one article: title, meta, body, link and chips."""

    DEFAULT_CSS = f"""
    ArticlePane Static {{ height: auto; }}
    ArticlePane #{_TITLE_ID} {{ text-style: bold; }}
    ArticlePane #{_META_ID} {{ color: $text-muted; }}
    ArticlePane #{_BODY_ID} {{ margin: 1 0; }}
    """

    def __init__(self, **kwargs: Any) -> None:
        """Build an empty pane.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(can_focus=False, **kwargs)

    def compose(self) -> ComposeResult:
        """Yield the lines of the pane."""
        yield Static("", id=_TITLE_ID, markup=False)
        yield Static("", id=_META_ID, markup=False)
        yield Static("", id=_BODY_ID, markup=False)
        yield Static("", id=_LINK_ID, markup=False)
        yield SiblingChips(id=_CHIPS_ID)

    def show(self, text: ArticleText) -> None:
        """Draw an article.

        Args:
            text: The article as the model spelled it.
        """
        for line_id, line_text in (
            (_TITLE_ID, text.title),
            (_META_ID, text.meta),
            # An empty body would keep a margin of two blank rows, so it is hidden.
            (_BODY_ID, text.body),
            (_LINK_ID, text.link),
        ):
            set_line(self.query_one(f"#{line_id}", Static), line_text)
        self.query_one(f"#{_CHIPS_ID}", SiblingChips).show(text)

    def show_sentence(self, sentence: str) -> None:
        """Draw one sentence in place of an article.

        Args:
            sentence: What the pane says, such as that no headline is chosen yet.
        """
        for line_id, line_text in (
            (_TITLE_ID, sentence),
            (_META_ID, ""),
            (_BODY_ID, ""),
            (_LINK_ID, ""),
        ):
            set_line(self.query_one(f"#{line_id}", Static), line_text)
        self.query_one(f"#{_CHIPS_ID}", SiblingChips).show(None)
