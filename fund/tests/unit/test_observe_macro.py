"""Tests for the ``observe`` reads of the ECO, FX, MKTS and TOP screens.

Each read passes through one ``fund.readers`` port, so the tests replace the factories
with the in-memory fakes of ``_macro_fakes``. A last group runs the real readers on the
SQLite test database to prove the composition.
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
import textwrap
import uuid

import pytest
from _macro_fakes import (
    FakeEconomicReader,
    FakeFxBoardReader,
    FakeMacroNewsReader,
    FakeMacroWorld,
    FakeMarketBoardReader,
    make_detail,
    make_headline,
    make_level,
    make_pair,
    make_points,
    make_quote,
    make_quote_board,
    make_sector,
    make_sector_board,
)
from portopt_db.macro_views import SeriesPoint
from portopt_db.models.macro.macro_regime import FredObservation, MacroNews
from portopt_db.models.market_data.fx_rates import FxRate
from portopt_db.models.market_data.market_summary import MarketSummary
from portopt_db.ports import (
    EconomicReader,
    FxBoardReader,
    MacroNewsReader,
    MarketBoardReader,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from fund import observe, readers

_SESSION = object()
_DAY = dt.date(2026, 12, 11)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeMacroWorld:
    """A world whose fakes stand in for the ``fund.readers`` factories."""
    fake_world = FakeMacroWorld()
    fake_world.install(monkeypatch)
    return fake_world


def test_the_fakes_satisfy_the_ports() -> None:
    world = FakeMacroWorld()

    assert isinstance(FakeEconomicReader(world), EconomicReader)
    assert isinstance(FakeFxBoardReader(world), FxBoardReader)
    assert isinstance(FakeMarketBoardReader(world), MarketBoardReader)
    assert isinstance(FakeMacroNewsReader(world), MacroNewsReader)


def test_economic_levels_asks_for_the_series_given(world: FakeMacroWorld) -> None:
    world.levels["DGS10"] = make_level()

    levels = observe.economic_levels(_SESSION, ("VIXCLS", "DGS10"))

    assert levels == (make_level(),)
    assert world.series_asked == [("VIXCLS", "DGS10")]
    assert world.sessions == [_SESSION]


def test_economic_history_is_the_series_asked(world: FakeMacroWorld) -> None:
    world.series_points["DGS10"] = make_points(4.1, 4.2)

    assert observe.economic_history(_SESSION, "DGS10") == make_points(4.1, 4.2)
    assert observe.economic_history(_SESSION, "VIXCLS") == ()


def test_fx_pairs_are_the_stored_ones(world: FakeMacroWorld) -> None:
    world.pairs = (make_pair(),)

    assert observe.fx_pairs(_SESSION) == (make_pair(),)


def test_fx_history_is_the_pair_asked_in_that_direction(
    world: FakeMacroWorld,
) -> None:
    world.pair_points[("EUR", "GBP")] = make_points(1.15, 1.16)

    assert observe.fx_history(_SESSION, "EUR", "GBP") == make_points(1.15, 1.16)
    assert observe.fx_history(_SESSION, "GBP", "EUR") == ()


def test_nothing_stored_reads_as_empty(world: FakeMacroWorld) -> None:
    assert observe.economic_levels(_SESSION, ("DGS10",)) == ()
    assert observe.fx_pairs(_SESSION) == ()


def test_market_quotes_are_the_stored_board(world: FakeMacroWorld) -> None:
    world.quote_board = make_quote_board(make_quote())

    assert observe.market_quotes(_SESSION) == make_quote_board(make_quote())


def test_market_sectors_are_those_of_the_region_asked(
    world: FakeMacroWorld,
) -> None:
    world.sector_boards["GB"] = make_sector_board("GB", make_sector())

    assert observe.market_sectors(_SESSION, "GB") == make_sector_board(
        "GB", make_sector()
    )
    assert observe.market_sectors(_SESSION, "IT").rows == ()


def test_a_sector_detail_is_that_of_the_sector_and_region_asked(
    world: FakeMacroWorld,
) -> None:
    world.sector_details[("technology", "US")] = make_detail()

    assert observe.market_sector_detail(_SESSION, "technology", "US") == make_detail()
    assert observe.market_sector_detail(_SESSION, "technology", "GB").companies == ()


def test_macro_headlines_are_those_of_the_theme_asked(
    world: FakeMacroWorld,
) -> None:
    world.news = (make_headline(themes=("yield_curve",)),)

    assert observe.macro_headlines(_SESSION, "yield_curve").total == 1
    assert observe.macro_headlines(_SESSION, "business_cycle").articles == ()
    assert observe.macro_headlines(_SESSION, None).articles == world.news


def test_a_macro_article_body_is_that_of_the_id_asked(world: FakeMacroWorld) -> None:
    article = make_headline()
    world.news_bodies[article.news_id] = "The text."

    assert observe.macro_article_body(_SESSION, article.news_id) == "The text."
    assert observe.macro_article_body(_SESSION, uuid.uuid4()) is None


def test_a_database_error_reaches_the_caller(world: FakeMacroWorld) -> None:
    world.errors["fx_pairs"] = OperationalError("SELECT 1", {}, Exception("lost"))

    with pytest.raises(OperationalError):
        observe.fx_pairs(_SESSION)


def _loaded_modules_after(statement: str) -> set[str]:
    code = textwrap.dedent(
        f"""
        import sys
        {statement}
        print("\\n".join(sorted(sys.modules)))
        """
    )
    probe_run = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(probe_run.stdout.split())


def test_importing_the_macro_reads_loads_no_database_layer() -> None:
    loaded = _loaded_modules_after("import fund.observe_macro")

    assert not {"sqlalchemy", "fund.readers"} & loaded
    assert not any(name.startswith("portopt_db.repositories") for name in loaded)


def test_importing_observe_loads_no_macro_repository() -> None:
    loaded = _loaded_modules_after("import fund.observe")

    assert not any(
        name.startswith("portopt_db.repositories.macro_views") for name in loaded
    )


@pytest.mark.parametrize(
    ("factory", "module"),
    [
        ("economic_reader", "economic_reader"),
        ("fx_board_reader", "fx_board_reader"),
        ("market_board_reader", "market_board_reader"),
        ("macro_news_reader", "macro_news_reader"),
    ],
)
def test_calling_a_factory_loads_the_repository_it_needs(
    factory: str, module: str
) -> None:
    loaded = _loaded_modules_after(f"import fund.readers; fund.readers.{factory}(None)")

    assert f"portopt_db.repositories.macro_views.{module}" in loaded


def test_the_real_readers_compose(db_session: Session) -> None:
    db_session.add_all(
        [
            FredObservation(series_id="DGS10", date=_DAY, value=4.25),
            FxRate(base_currency="EUR", quote_currency="GBP", date=_DAY, rate=1.1545),
        ]
    )
    db_session.flush()

    (level,) = observe.economic_levels(db_session, ("DGS10",))
    (pair,) = observe.fx_pairs(db_session)

    assert isinstance(readers.economic_reader(db_session), EconomicReader)
    assert isinstance(readers.fx_board_reader(db_session), FxBoardReader)
    assert (level.latest, pair.base, pair.quote, pair.rate) == (
        4.25,
        "EUR",
        "GBP",
        1.1545,
    )
    assert observe.economic_history(db_session, "DGS10") == (SeriesPoint(_DAY, 4.25),)
    assert observe.fx_history(db_session, "EUR", "GBP") == (SeriesPoint(_DAY, 1.1545),)


def test_the_real_market_reader_composes(db_session: Session) -> None:
    db_session.add(MarketSummary(market="US", symbol="^GSPC", as_of=_DAY, price=7000))
    db_session.flush()

    (quote,) = observe.market_quotes(db_session).rows

    assert isinstance(readers.market_board_reader(db_session), MarketBoardReader)
    assert (quote.symbol, quote.price) == ("^GSPC", 7000.0)
    assert observe.market_sectors(db_session, "US").rows == ()
    assert observe.market_sector_detail(db_session, "energy", "US").as_of is None


def test_the_real_news_reader_composes(db_session: Session) -> None:
    db_session.add(MacroNews(news_id="n1", title="Title", snippet="Text."))
    db_session.flush()

    (article,) = observe.macro_headlines(db_session, None).articles

    assert isinstance(readers.macro_news_reader(db_session), MacroNewsReader)
    assert (article.title, article.themes) == ("Title", ())
    assert observe.macro_article_body(db_session, article.news_id) == "Text."
